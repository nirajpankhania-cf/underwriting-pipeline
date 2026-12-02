import json
from datetime import date
from typing import Any

import pytest
from anthropic import AnthropicFoundry
from conftest import EXPECTED_RISK, PRIYA, RISK_REPLY, FakeClient, make_trace

from underwriting.agents.risk_scoring import PROMPT_VERSION, risk_scoring_agent
from underwriting.llm import AgentFailure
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


def _sent(client: FakeClient) -> dict[str, Any]:
    # The JSON the agent sent as the user message of its only call.
    (message,) = client.calls[0]["messages"]
    return json.loads(message["content"])


# ---------- risk_scoring_agent ----------


def test_risk_scoring_agent_valid_reply_returns_parsed_risk_output(
    fake_model_name: None, trace: StageTrace
) -> None:
    assert risk_scoring_agent(INPUT, FakeClient(RISK_REPLY), trace) == EXPECTED_RISK


def test_risk_scoring_agent_valid_reply_makes_one_call(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert len(client.calls) == 1


def test_risk_scoring_agent_sends_intake_plus_enrichment_sections(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert set(_sent(client)) == {"intake", "enrichment"}


def test_risk_scoring_agent_sends_applicant_name_in_intake(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert _sent(client)["intake"]["applicant"]["full_name"] == "Priya Shah"


def test_risk_scoring_agent_sends_every_record_id_in_enrichment(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RISK_REPLY)

    risk_scoring_agent(INPUT, client, trace)

    assert [r["record_id"] for r in _sent(client)["enrichment"]["records"]] == RECORD_IDS


@pytest.mark.parametrize(
    "reply",
    ["not json", RISK_REPLY.replace('"overall_score": 25', '"overall_score": 101')],
    ids=["not-json", "overall-score-out-of-range"],
)
def test_risk_scoring_agent_three_invalid_replies_raises_agent_failure(
    fake_model_name: None, trace: StageTrace, reply: str, backoff_waits: list[float]
) -> None:
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure):
        risk_scoring_agent(INPUT, client, trace, sleep=backoff_waits.append)


def test_risk_scoring_agent_valid_reply_writes_ok_trace_entry(
    fake_model_name: None, trace: StageTrace
) -> None:
    risk_scoring_agent(INPUT, FakeClient(RISK_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert (entry.status, entry.error) == ("ok", None)


def test_risk_scoring_agent_trace_entry_cites_records_under_prompt_version(
    fake_model_name: None, trace: StageTrace
) -> None:
    risk_scoring_agent(INPUT, FakeClient(RISK_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert (entry.source_ids, entry.prompt_version) == (RECORD_IDS, PROMPT_VERSION)


# ---------- real model (slow) ----------


@pytest.fixture(scope="module")
def real_risk_output(tmp_path_factory: pytest.TempPathFactory) -> RiskOutput:
    # One paid call per module; every real test below reads this cached output.
    client = AnthropicFoundry(max_retries=0)
    trace = make_trace(tmp_path_factory.mktemp("trace") / "x.jsonl")
    return risk_scoring_agent(INPUT, client, trace)


@pytest.mark.slow
@pytest.mark.eval
def test_real_risk_scoring_agent_scores_priya_within_0_to_100(
    real_risk_output: RiskOutput,
) -> None:
    assert 0 <= real_risk_output.overall_score <= 100


@pytest.mark.slow
@pytest.mark.eval
def test_real_risk_scoring_agent_scores_priya_with_at_least_one_factor(
    real_risk_output: RiskOutput,
) -> None:
    assert len(real_risk_output.factors) >= 1
