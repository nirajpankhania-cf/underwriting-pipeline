"""Orchestrator: runs the agents in a fixed order through the case record.

The order is intake, enrichment, risk scoring, then recommendation. After the last stage the
orchestrator alone writes the decision: the recommendation, unless a code rule in decision.py
moves it to refer. It then completes the case.
If a stage fails after its retries, or raises anything else, the orchestrator refers the case to
a human and runs nothing further: no score is invented and the recommendation agent is never
called. The one error it lets through is a case record that cannot be saved. Before anything
runs, it also raises for a case_id that is not a plain file name and for a case file that is
already there, unless told to overwrite it.

Only this module reads or writes the record. Each stage gets a typed input holding
just the sections it may read, and its output is written to its own section once.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, TypeVar
from uuid import uuid4

import structlog
from structlog.contextvars import bound_contextvars

from underwriting.agents.enrichment import enrichment_agent, providers_without_data
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.decision import final_decision
from underwriting.llm import MAX_ATTEMPTS, AgentFailure, LLMClient, Sleep, detect_env
from underwriting.state import (
    STAGES,
    CaseRecord,
    EnrichmentInput,
    Escalation,
    IntakeInput,
    RecommendationInput,
    RiskScoringInput,
    Stage,
)
from underwriting.tracing import Env, StageTrace

log = structlog.get_logger()

T = TypeVar("T")


@dataclass(frozen=True)
class Run:
    """One case run: the client it calls, where it writes, and the stage traces so far."""

    client: LLMClient
    cases_dir: Path
    traces_dir: Path
    env: Env
    sleep: Sleep
    traces: list[StageTrace] = field(default_factory=list)


def run_case(
    case_id: str,
    raw_application: dict[str, Any],
    client: LLMClient,
    *,
    cases_dir: Path,
    traces_dir: Path,
    sleep: Sleep = time.sleep,
    overwrite: bool = False,
) -> CaseRecord:
    """Run the four stages for one application and return the completed or escalated record.

    A case file from an earlier run is the audit record, so it is kept and FileExistsError is
    raised, unless overwrite is True: then the case file is replaced and the old trace removed.
    """
    run = Run(client, cases_dir, traces_dir, detect_env(client), sleep)
    record = CaseRecord(
        case_id=case_id,
        trace_id=uuid4().hex,
        created_at=datetime.now(UTC),
        raw_application=raw_application,
    )
    case_file = cases_dir / f"{case_id}.json"
    if case_file.exists() and not overwrite:
        raise FileExistsError(f"{case_file} already exists; pass overwrite=True to replace it")
    started = perf_counter()
    with bound_contextvars(case_id=case_id, trace_id=record.trace_id):
        log.info("case_started")
        _save(record, run.cases_dir)
        if overwrite:  # after the save, so a failed save leaves the old run whole
            (traces_dir / f"{case_id}.jsonl").unlink(missing_ok=True)
        # An escalated case is a normal exit: _stage has already referred it, saved it and
        # logged it, and the stages after the failed one never ran.
        with suppress(AgentFailure):
            _run_stages(run, record)
            _decide(record)
            record.status = "completed"
            _save(record, run.cases_dir)
            log.info(
                "case_completed",
                decision=record.decision,
                overrides=len(record.decision_overrides),
                total_duration_ms=_elapsed_ms(started),
                total_tokens=sum(trace.tokens_used() for trace in run.traces),
                total_cost_usd=_total_cost(run.traces),
            )
        _warn_unpriced(run)
    return record


def _run_stages(run: Run, record: CaseRecord) -> None:
    """The fixed chain. Each stage reads earlier sections and writes its own once."""
    with _stage(run, record, "intake", reads=["raw_application"]) as trace:
        data = IntakeInput(raw_application=record.raw_application)
        record.intake = intake_agent(data, run.client, trace, sleep=run.sleep)

    with _stage(run, record, "enrichment", reads=["intake"]) as trace:
        enrichment_data = EnrichmentInput(intake=_written(record.intake))
        record.enrichment = enrichment_agent(enrichment_data, run.client, trace, sleep=run.sleep)

    with _stage(run, record, "risk_scoring", reads=["intake", "enrichment"]) as trace:
        risk_data = RiskScoringInput(
            intake=_written(record.intake), enrichment=_written(record.enrichment)
        )
        record.risk = risk_scoring_agent(risk_data, run.client, trace, sleep=run.sleep)

    reads = ["intake", "enrichment.findings", "risk"]  # docs/DESIGN.md reads table
    with _stage(run, record, "recommendation", reads=reads) as trace:
        recommendation_data = RecommendationInput(
            intake=_written(record.intake),
            findings=_written(record.enrichment).findings,
            risk=_written(record.risk),
        )
        record.recommendation = recommendation_agent(
            recommendation_data, run.client, trace, sleep=run.sleep
        )


def _decide(record: CaseRecord) -> None:
    """Write the final decision. This guardrail is code, not a prompt (docs/DESIGN.md)."""
    enrichment = _written(record.enrichment)
    record.decision, record.decision_overrides = final_decision(
        _written(record.recommendation).decision,
        score=_written(record.risk).overall_score,
        missing_fields=_written(record.intake).missing_fields,
        data_gaps=enrichment.data_gaps,
        providers_without_data=providers_without_data(enrichment.records),
        fallback_stages=record.fallback_stages,
    )


@contextmanager
def _stage(run: Run, record: CaseRecord, stage: Stage, *, reads: list[str]) -> Iterator[StageTrace]:
    """Log, trace, time and save one stage. The body writes the stage's section."""
    trace = StageTrace(
        path=run.traces_dir / f"{record.case_id}.jsonl",
        case_id=record.case_id,
        trace_id=record.trace_id,
        step=stage,
        agent=f"{stage}_agent",
        input_source=reads,
        state_writes=stage,
        env=run.env,
    )
    run.traces.append(trace)
    started = perf_counter()
    with bound_contextvars(agent=trace.agent):
        log.info("stage_started", reads=reads)
        try:
            yield trace
        except AgentFailure as exc:
            _escalate(record, stage, exc, run.cases_dir)
            raise
        except Exception as exc:
            # Rule 9, never crash: a bug, a bad fixture or a full disk is referred like any
            # other failure. Only the error's type is kept; its message can quote applicant data.
            log.error("stage_crashed", error=type(exc).__name__)
            crash = AgentFailure(len(trace.entries), f"unexpected {type(exc).__name__}")
            _escalate(record, stage, crash, run.cases_dir)
            raise crash from exc
        record.stage_status[stage] = "ok"
        if any(entry.attempt > MAX_ATTEMPTS for entry in trace.entries):
            record.fallback_stages.append(stage)  # the primary failed and the fallback answered
        _save(record, run.cases_dir)
        log.info(
            "stage_completed",
            duration_ms=_elapsed_ms(started),
            tokens=trace.tokens_used(),
            cost_usd=trace.cost_usd(),
        )


def _escalate(record: CaseRecord, stage: Stage, failure: AgentFailure, cases_dir: Path) -> None:
    """Refer the case to a human (CLAUDE.md rule 9). This guardrail is code, not a prompt.

    The failed stage's section stays empty, every later stage is skipped, and the decision
    is refer. An escalated record cannot carry approve or deny: the save rejects it.
    """
    record.stage_status[stage] = "failed"
    for later in STAGES[STAGES.index(stage) + 1 :]:
        record.stage_status[later] = "skipped"
    record.escalation = Escalation(
        failed_stage=stage, error=failure.error, attempts=failure.attempts
    )
    record.decision = "refer"
    record.status = "escalated"
    _save(record, cases_dir)
    log.error("case_escalated", failed_stage=stage, attempts=failure.attempts, reason=failure.error)


def _written(section: T | None) -> T:
    """A stage may only read a section an earlier stage has written."""
    if section is None:
        raise RuntimeError("upstream section has not been written")
    return section


def _warn_unpriced(run: Run) -> None:
    """A live model missing from costs.py leaves cost_usd null in the trace. Say so once."""
    models = sorted({e.model for t in run.traces for e in t.entries if e.cost_usd is None})
    if run.env == "local-live" and models:
        log.warning("model_unpriced", models=models)


def _total_cost(traces: list[StageTrace]) -> float | None:
    priced = [cost for trace in traces if (cost := trace.cost_usd()) is not None]
    return sum(priced) if priced else None


def _save(record: CaseRecord, cases_dir: Path) -> None:
    """Write a temp file, then replace: a kill mid-write cannot leave half a record behind."""
    cases_dir.mkdir(parents=True, exist_ok=True)
    path = cases_dir / f"{record.case_id}.json"
    temp = path.with_suffix(".json.tmp")
    try:
        temp.write_text(record.checked_json(), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _elapsed_ms(since: float) -> int:
    return int((perf_counter() - since) * 1000)
