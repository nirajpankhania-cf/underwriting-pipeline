"""risk_scoring_agent scores a hand-written intake and enrichment pair through one model call."""

import json
from datetime import date

import pytest
from anthropic import AnthropicFoundry
from dotenv import load_dotenv
from fakes import FakeClient
from test_enrichment import PRIYA

from underwriting.agents.risk_scoring import PROMPT_VERSION, risk_scoring_agent
from underwriting.llm import AgentFailure
from underwriting.state import (
    EnrichmentOutput,
    EnrichmentRecord,
    Finding,
    RiskFactor,
    RiskOutput,
    RiskScoringInput,
)
from underwriting.tracing import StageTrace, read_trace

RECORD_IDS = ["claims-001", "credit-001", "loc-SW1A"]


def record(source: str, record_id: str, data: dict[str, object]) -> EnrichmentRecord:
    return EnrichmentRecord(
        source=source,
        record_id=record_id,
        fixture_version="2026-12-01",
        as_of=date(2026, 11, 30),
        data=data,
    )


ENRICHMENT = EnrichmentOutput(
    records=[
        record(
            "claims_history",
            "claims-001",
            {"claims_last_5_years": 0, "at_fault_claims": 0, "last_claim_date": None},
        ),
        record("credit_band", "credit-001", {"band": "B"}),
        record("location_hazard", "loc-SW1A", {"theft_rate": "medium", "flood_risk": "low"}),
    ],
    findings=[
        Finding(text="No claims in the last five years.", source_ids=["claims-001"]),
        Finding(text="Medium theft rate for the SW1A area.", source_ids=["loc-SW1A"]),
    ],
    data_gaps=["policy.annual_mileage was not given"],
)

INPUT = RiskScoringInput(intake=PRIYA, enrichment=ENRICHMENT)

CANNED_REPLY = """{
  "factors": [
    {"name": "claims_history", "score": 10, "note": "No claims in five years."},
    {"name": "credit_band", "score": 30, "note": "Band B is a good credit band."},
    {"name": "location_hazard", "score": 45, "note": "Medium theft rate, low flood risk."}
  ],
  "overall_score": 25,
  "rationale": "Clean record and good credit; annual mileage is missing."
}"""

EXPECTED = RiskOutput(
    factors=[
        RiskFactor(name="claims_history", score=10, note="No claims in five years."),
        RiskFactor(name="credit_band", score=30, note="Band B is a good credit band."),
        RiskFactor(name="location_hazard", score=45, note="Medium theft rate, low flood risk."),
    ],
    overall_score=25,
    rationale="Clean record and good credit; annual mileage is missing.",
)


@pytest.fixture
def fake_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")


def test_scores_input_from_one_call(fake_model_name: None, trace: StageTrace) -> None:
    client = FakeClient(CANNED_REPLY)

    output = risk_scoring_agent(INPUT, client, trace)

    assert output == EXPECTED
    assert len(client.calls) == 1
    (message,) = client.calls[0]["messages"]
    sent = json.loads(message["content"])
    assert set(sent) == {"intake", "enrichment"}
    assert sent["intake"]["applicant"]["full_name"] == "Priya Shah"
    for record_id in RECORD_IDS:
        assert record_id in json.dumps(sent["enrichment"])


@pytest.mark.parametrize(
    "reply",
    ["not json", CANNED_REPLY.replace('"overall_score": 25', '"overall_score": 101')],
    ids=["not-json", "overall-score-out-of-range"],
)
def test_rejects_reply_that_is_not_valid_risk_output(
    fake_model_name: None, trace: StageTrace, reply: str, backoff_waits: list[float]
) -> None:
    client = FakeClient(reply, reply, reply)
    with pytest.raises(AgentFailure):
        risk_scoring_agent(INPUT, client, trace, sleep=backoff_waits.append)


def test_trace_entry_is_ok_and_cites_the_records(fake_model_name: None, trace: StageTrace) -> None:
    risk_scoring_agent(INPUT, FakeClient(CANNED_REPLY), trace)

    (entry,) = read_trace(trace.path)
    assert entry.status == "ok"
    assert entry.error is None
    assert entry.source_ids == RECORD_IDS
    assert entry.prompt_version == PROMPT_VERSION


@pytest.mark.slow
@pytest.mark.eval
def test_live_model_scores_priya_shah(trace: StageTrace) -> None:
    load_dotenv()
    client = AnthropicFoundry(max_retries=0)

    output = risk_scoring_agent(INPUT, client, trace)

    print(output)
    assert 0 <= output.overall_score <= 100
    assert len(output.factors) >= 1
