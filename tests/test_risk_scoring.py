from datetime import date

import pytest
from conftest import EXPECTED_RISK, PRIYA, RISK_REPLY, FakeClient, make_trace

from underwriting.agents.risk_scoring import PROMPT_VERSION, SYSTEM_PROMPT, risk_scoring_agent
from underwriting.costs import BUDGET
from underwriting.decision import DENY_FROM
from underwriting.foundry import FoundryAdapter
from underwriting.llm import AgentFailure, detect_env
from underwriting.state import (
    EnrichmentOutput,
    EnrichmentRecord,
    Finding,
    RiskOutput,
    RiskScoringInput,
)
from underwriting.tracing import StageTrace, read_trace

RECORD_IDS = ["claims-001", "credit-001", "loc-SW1A"]


def _record(source: str, record_id: str, data: dict[str, object]) -> EnrichmentRecord:
    return EnrichmentRecord(
        source=source,
        record_id=record_id,
        fixture_version="2026-12-01",
        as_of=date(2026, 11, 30),
        data=data,
    )


ENRICHMENT = EnrichmentOutput(
    records=[
        _record(
            "claims_history",
            "claims-001",
            {"claims_last_5_years": 0, "at_fault_claims": 0, "last_claim_date": None},
        ),
        _record("credit_band", "credit-001", {"band": "B"}),
        _record("location_hazard", "loc-SW1A", {"theft_rate": "medium", "flood_risk": "low"}),
    ],
    findings=[
        Finding(text="No claims in the last five years.", source_ids=["claims-001"]),
        Finding(text="Medium theft rate for the SW1A area.", source_ids=["loc-SW1A"]),
    ],
    data_gaps=["policy.annual_mileage was not given"],
)

INPUT = RiskScoringInput(intake=PRIYA, enrichment=ENRICHMENT)


def _with_overall_score(score: str) -> str:
    # RISK_REPLY with its overall_score written as `score`, exactly as JSON text.
    return RISK_REPLY.replace('"overall_score": 25', f'"overall_score": {score}')


# Scores the gate accepts, as JSON text, and the int each becomes. Pydantic's lax mode turns a
# numeric string or a whole float into an int; a fractional float is refused (see below).
ACCEPTED_SCORES = [
    pytest.param('"25"', 25, id="numeric-string"),
    pytest.param("25.0", 25, id="whole-float"),
    pytest.param("0", 0, id="lowest"),
    pytest.param("100", 100, id="highest"),
]


# ---------- risk_scoring_agent ----------


def test_risk_scoring_agent_valid_reply_returns_parsed_risk_output(trace: StageTrace) -> None:
    assert risk_scoring_agent(INPUT, FakeClient(RISK_REPLY), trace) == EXPECTED_RISK


def test_risk_scoring_agent_sends_intake_plus_enrichment_sections(trace: StageTrace) -> None:
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert set(client.sent()) == {"intake", "enrichment"}


def test_risk_scoring_agent_sends_applicant_name_in_intake(trace: StageTrace) -> None:
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert client.sent()["intake"]["applicant"]["full_name"] == "Priya Shah"


def test_risk_scoring_agent_sends_every_record_id_in_enrichment(trace: StageTrace) -> None:
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert [r["record_id"] for r in client.sent()["enrichment"]["records"]] == RECORD_IDS


def test_risk_scoring_agent_sends_its_system_prompt(trace: StageTrace) -> None:
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert client.calls[0]["system"] == SYSTEM_PROMPT
    assert client.calls[0]["system"].startswith("You are the risk scoring step")


def test_risk_scoring_agent_max_tokens_leaves_room_for_its_output_budget(trace: StageTrace) -> None:
    # A cap under the docs/DESIGN.md budget would cut a normal reply short.
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert client.calls[0]["max_tokens"] >= BUDGET["risk_scoring"].output_tokens


@pytest.mark.parametrize(
    "reply",
    ["not json", _with_overall_score("101"), _with_overall_score("25.5")],
    ids=["not-json", "overall-score-out-of-range", "overall-score-fractional"],
)
def test_risk_scoring_agent_three_invalid_replies_raises_agent_failure(
    trace: StageTrace, reply: str, backoff_waits: list[float]
) -> None:
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure):
        risk_scoring_agent(INPUT, client, trace, sleep=backoff_waits.append)


@pytest.mark.parametrize(("score", "expected"), ACCEPTED_SCORES)
def test_risk_scoring_agent_accepted_overall_score_becomes_an_int(
    trace: StageTrace, score: str, expected: int
) -> None:
    risk = risk_scoring_agent(INPUT, FakeClient(_with_overall_score(score)), trace)

    assert (risk.overall_score, type(risk.overall_score)) == (expected, int)


def test_risk_scoring_agent_valid_reply_writes_ok_trace_entry(trace: StageTrace) -> None:
    risk_scoring_agent(INPUT, FakeClient(RISK_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert (entry.status, entry.error) == ("ok", None)


def test_risk_scoring_agent_trace_entry_cites_records_under_prompt_version(
    trace: StageTrace,
) -> None:
    risk_scoring_agent(INPUT, FakeClient(RISK_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert (entry.source_ids, entry.prompt_version) == (RECORD_IDS, PROMPT_VERSION)


# ---------- real model (slow) ----------


RealRisk = tuple[RiskOutput, StageTrace]


@pytest.fixture(scope="module")
def real_risk(tmp_path_factory: pytest.TempPathFactory) -> RealRisk:
    # One paid call per module; every real test below reads this cached output and its trace.
    client = FoundryAdapter()
    trace = make_trace(tmp_path_factory.mktemp("trace") / "risk.jsonl", detect_env(client))
    return risk_scoring_agent(INPUT, client, trace), trace


@pytest.mark.slow
@pytest.mark.eval
def test_real_risk_scoring_agent_clean_record_scores_below_the_deny_band(
    real_risk: RealRisk,
) -> None:
    # No claims, credit band B and a medium-theft area: nothing here justifies a deny.
    risk, _ = real_risk

    assert risk.overall_score < DENY_FROM


@pytest.mark.slow
@pytest.mark.eval
def test_real_risk_scoring_agent_rationale_mentions_the_mileage_gap(real_risk: RealRisk) -> None:
    # The prompt asks the rationale to mention every data gap; INPUT has one, the mileage.
    risk, _ = real_risk

    assert "mileage" in risk.rationale.lower()


@pytest.mark.slow
@pytest.mark.eval
def test_real_risk_scoring_agent_traces_one_ok_attempt(real_risk: RealRisk) -> None:
    _, trace = real_risk

    assert [entry.status for entry in trace.entries] == ["ok"]
