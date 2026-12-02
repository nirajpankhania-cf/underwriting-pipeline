"""A failed stage is retried, then escalated: the case is referred, nothing is invented."""

import json
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeClient, timeout
from structlog.contextvars import merge_contextvars
from structlog.testing import capture_logs
from structlog.typing import EventDict
from test_enrichment import CANNED_REPLY as ENRICHMENT_REPLY
from test_intake import APPLICATION
from test_intake import CANNED_REPLY as INTAKE_REPLY
from test_intake import EXPECTED as EXPECTED_INTAKE
from test_recommendation import CANNED_REPLY as RECOMMENDATION_REPLY
from test_risk_scoring import CANNED_REPLY as RISK_REPLY
from test_risk_scoring import EXPECTED as EXPECTED_RISK

from underwriting.llm import Sleep
from underwriting.pipeline import run_case
from underwriting.state import CaseRecord, Escalation

CASE_ID = "case-001"


@pytest.fixture(autouse=True)
def fake_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")
    monkeypatch.delenv("CI", raising=False)


def read_entries(tmp_path: Path, step: str | None = None) -> list[dict[str, Any]]:
    lines = (tmp_path / "traces" / f"{CASE_ID}.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines]
    return [entry for entry in entries if step is None or entry["step"] == step]


def read_case(tmp_path: Path) -> CaseRecord:
    """Re-validates the saved record, so an escalated record that breaks a guardrail fails here."""
    return CaseRecord.model_validate_json((tmp_path / "cases" / f"{CASE_ID}.json").read_text())


def no_sleep(_: float) -> None:
    pass


def run(
    tmp_path: Path, client: FakeClient, sleep: Sleep = no_sleep
) -> tuple[CaseRecord, list[EventDict]]:
    """No exception may escape run_case: a failure is an outcome, not a crash."""
    with capture_logs(processors=[merge_contextvars]) as events:
        record = run_case(
            CASE_ID,
            APPLICATION,
            client,
            cases_dir=tmp_path / "cases",
            traces_dir=tmp_path / "traces",
            sleep=sleep,
        )
    return record, events


def named(events: list[EventDict], name: str) -> list[EventDict]:
    return [event for event in events if event["event"] == name]


def test_one_timeout_in_risk_scoring_is_retried_and_the_case_completes(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    client = FakeClient(INTAKE_REPLY, ENRICHMENT_REPLY, timeout(), RISK_REPLY, RECOMMENDATION_REPLY)

    record, events = run(tmp_path, client, backoff_waits.append)

    assert record.status == "completed"
    assert record.escalation is None
    assert set(record.stage_status.values()) == {"ok"}
    assert record.risk == EXPECTED_RISK
    assert record.recommendation is not None
    assert record.decision == record.recommendation.decision
    assert read_case(tmp_path) == record
    assert len(read_entries(tmp_path)) == 5
    first, second = read_entries(tmp_path, "risk_scoring")
    assert (first["attempt"], first["status"], first["state_writes"]) == (1, "timeout", None)
    assert (first["output"], first["tokens_used"]) == (None, 0)
    assert first["error"].startswith("APITimeoutError: ")
    assert (second["attempt"], second["status"], second["state_writes"]) == (
        2,
        "ok",
        "risk_scoring",
    )
    assert backoff_waits == [1.0]
    (retry,) = named(events, "llm_retry")
    assert (retry["agent"], retry["attempt"], retry["wait_s"]) == ("risk_scoring_agent", 1, 1.0)
    assert retry["error"] == "APITimeoutError"
    assert named(events, "case_escalated") == []
    assert events[-1]["event"] == "case_completed"


def test_risk_scoring_timing_out_three_times_refers_the_case_to_a_human(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    client = FakeClient(INTAKE_REPLY, ENRICHMENT_REPLY, timeout(), timeout(), timeout())

    record, events = run(tmp_path, client, backoff_waits.append)

    assert len(client.calls) == 5  # three risk scoring attempts; recommendation never called
    assert record.status == "escalated"
    assert record.decision == "refer"
    assert record.escalation is not None
    assert record.escalation.failed_stage == "risk_scoring"
    assert record.escalation.attempts == 3
    assert record.escalation.error.startswith("APITimeoutError: ")
    assert record.risk is None
    assert record.recommendation is None
    assert record.intake == EXPECTED_INTAKE  # what completed before the failure is kept
    assert record.enrichment is not None
    assert record.stage_status == {
        "intake": "ok",
        "enrichment": "ok",
        "risk_scoring": "failed",
        "recommendation": "skipped",
    }
    assert read_case(tmp_path) == record

    assert len(read_entries(tmp_path)) == 5
    attempts = read_entries(tmp_path, "risk_scoring")
    assert [entry["attempt"] for entry in attempts] == [1, 2, 3]
    assert {entry["status"] for entry in attempts} == {"timeout"}
    assert {entry["state_writes"] for entry in attempts} == {None}
    assert read_entries(tmp_path, "recommendation") == []
    assert backoff_waits == [1.0, 2.0]

    retries = named(events, "llm_retry")
    assert [(e["agent"], e["attempt"], e["wait_s"]) for e in retries] == [
        ("risk_scoring_agent", 1, 1.0),
        ("risk_scoring_agent", 2, 2.0),
    ]
    (escalated,) = named(events, "case_escalated")
    assert escalated["log_level"] == "error"
    assert (escalated["failed_stage"], escalated["attempts"]) == ("risk_scoring", 3)
    assert escalated["reason"].startswith("APITimeoutError: ")
    assert events[-1] is escalated
    assert named(events, "case_completed") == []
    stage_events = [(e["event"], e["agent"]) for e in events if e["event"].startswith("stage_")]
    assert ("stage_completed", "risk_scoring_agent") not in stage_events
    assert ("stage_started", "recommendation_agent") not in stage_events
    for event in events:
        assert "Priya" not in repr(event) and "Corolla" not in repr(event)


def test_three_invalid_intake_replies_escalate_before_any_section_is_written(
    tmp_path: Path,
) -> None:
    client = FakeClient("not json", "not json", "not json")

    record, events = run(tmp_path, client)

    assert len(client.calls) == 3
    assert record.status == "escalated"
    assert record.decision == "refer"
    assert record.escalation == Escalation(
        failed_stage="intake",
        error="InvalidOutput: Expecting value: line 1 column 1 (char 0)",
        attempts=3,
    )
    assert record.intake is None
    assert record.stage_status == {
        "intake": "failed",
        "enrichment": "skipped",
        "risk_scoring": "skipped",
        "recommendation": "skipped",
    }
    assert read_case(tmp_path) == record
    assert [e["status"] for e in read_entries(tmp_path)] == ["invalid_output"] * 3
    gates = named(events, "gate_failed")
    assert len(gates) == 3
    assert all(g["agent"] == "intake_agent" and "not json" not in repr(g) for g in gates)


def test_failure_in_the_last_stage_keeps_the_risk_score_and_still_refers(
    tmp_path: Path,
) -> None:
    client = FakeClient(INTAKE_REPLY, ENRICHMENT_REPLY, RISK_REPLY, timeout(), timeout(), timeout())

    record, _ = run(tmp_path, client)

    assert len(client.calls) == 6
    assert record.status == "escalated"
    assert record.decision == "refer"
    assert record.escalation is not None
    assert record.escalation.failed_stage == "recommendation"
    assert record.risk == EXPECTED_RISK
    assert record.recommendation is None
    assert record.stage_status["risk_scoring"] == "ok"
    assert record.stage_status["recommendation"] == "failed"
    assert read_case(tmp_path) == record
    assert len(read_entries(tmp_path)) == 6
