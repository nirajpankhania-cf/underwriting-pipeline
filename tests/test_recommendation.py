import json
from datetime import date
from typing import Any

import pytest
from anthropic import AnthropicFoundry
from conftest import RECOMMENDATION_REPLY, FakeClient, make_trace

from underwriting.agents.recommendation import PROMPT_VERSION, recommendation_agent
from underwriting.llm import AgentFailure
from underwriting.state import (
    Applicant,
    Finding,
    IntakeOutput,
    PolicyRequest,
    RecommendationInput,
    RecommendationOutput,
    RiskFactor,
    RiskOutput,
    Vehicle,
)
from underwriting.tracing import StageTrace, read_trace

# Unlike conftest's PRIYA, this intake is complete: mileage given, nothing missing.
INTAKE = IntakeOutput(
    applicant=Applicant(
        full_name="Priya Shah",
        date_of_birth=date(1988, 3, 14),
        licence_years=12,
        postcode="SW1A 1AA",
    ),
    vehicle=Vehicle(make="Toyota", model="Corolla", year=2020, estimated_value=14500.0),
    policy=PolicyRequest(coverage="comprehensive", annual_mileage=8000),
    missing_fields=[],
)

INCOMPLETE_INTAKE = IntakeOutput(
    applicant=INTAKE.applicant,
    vehicle=INTAKE.vehicle,
    policy=PolicyRequest(coverage="comprehensive", annual_mileage=None),
    missing_fields=["policy.annual_mileage"],
)

FINDINGS = [
    Finding(text="No claims in the last five years.", source_ids=["claims-001"]),
    Finding(text="Medium theft rate for the SW1A area.", source_ids=["loc-SW1A", "claims-001"]),
]

RISK = RiskOutput(
    factors=[
        RiskFactor(name="claims_history", score=10, note="No claims in five years."),
        RiskFactor(name="location_hazard", score=45, note="Medium theft rate, low flood risk."),
    ],
    overall_score=25,
    rationale="Clean record in a medium-theft area.",
)

INPUT = RecommendationInput(intake=INTAKE, findings=FINDINGS, risk=RISK)
INCOMPLETE_INPUT = RecommendationInput(intake=INCOMPLETE_INTAKE, findings=FINDINGS, risk=RISK)

# The record ids the findings cite, unique, in first-seen order.
CITED_IDS = ["claims-001", "loc-SW1A"]

EXPECTED = RecommendationOutput(
    decision="approve",
    reasons=["No claims in five years.", "The overall risk score of 25 is low."],
    conditions=["Vehicle kept in a locked garage overnight."],
)

# What the code guardrail turns EXPECTED into when a required field is missing.
REFERRED = RecommendationOutput(
    decision="refer",
    reasons=[
        *EXPECTED.reasons,
        "Referred because required fields are missing: policy.annual_mileage.",
    ],
    conditions=EXPECTED.conditions,
)

INVALID_REPLIES = [
    "not json",
    RECOMMENDATION_REPLY.replace('"approve"', '"maybe"'),
    RECOMMENDATION_REPLY.replace(
        '["No claims in five years.", "The overall risk score of 25 is low."]', "[]"
    ),
]
INVALID_IDS = ["not-json", "decision-maybe", "empty-reasons"]


def _sent(client: FakeClient) -> dict[str, Any]:
    (message,) = client.calls[0]["messages"]
    return json.loads(message["content"])


# ---------- recommendation_agent ----------


def test_recommendation_agent_valid_reply_returns_parsed_output(
    fake_model_name: None, trace: StageTrace
) -> None:
    assert recommendation_agent(INPUT, FakeClient(RECOMMENDATION_REPLY), trace) == EXPECTED


def test_recommendation_agent_valid_reply_makes_one_call(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert len(client.calls) == 1


def test_recommendation_agent_sends_intake_findings_risk_keys(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert set(_sent(client)) == {"intake", "findings", "risk"}


def test_recommendation_agent_sends_applicant_name(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert _sent(client)["intake"]["applicant"]["full_name"] == "Priya Shah"


def test_recommendation_agent_sends_every_finding(fake_model_name: None, trace: StageTrace) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert len(_sent(client)["findings"]) == len(FINDINGS)


def test_recommendation_agent_sends_overall_risk_score(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert _sent(client)["risk"]["overall_score"] == 25


@pytest.mark.parametrize("reply", INVALID_REPLIES, ids=INVALID_IDS)
def test_recommendation_agent_three_invalid_replies_raises_agent_failure(
    fake_model_name: None, trace: StageTrace, backoff_waits: list[float], reply: str
) -> None:
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure):
        recommendation_agent(INPUT, client, trace, sleep=backoff_waits.append)


def test_recommendation_agent_missing_field_refers_with_the_field_named(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    output = recommendation_agent(INCOMPLETE_INPUT, client, trace)

    assert output == REFERRED


def test_recommendation_agent_valid_reply_traces_ok_with_no_error(
    fake_model_name: None, trace: StageTrace
) -> None:
    recommendation_agent(INPUT, FakeClient(RECOMMENDATION_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert (entry.status, entry.error) == ("ok", None)


def test_recommendation_agent_traces_the_cited_record_ids(
    fake_model_name: None, trace: StageTrace
) -> None:
    recommendation_agent(INPUT, FakeClient(RECOMMENDATION_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert entry.source_ids == CITED_IDS


def test_recommendation_agent_traces_the_prompt_version(
    fake_model_name: None, trace: StageTrace
) -> None:
    recommendation_agent(INPUT, FakeClient(RECOMMENDATION_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert entry.prompt_version == PROMPT_VERSION


# ---------- real model (slow) ----------


@pytest.fixture(scope="module")
def real_output(tmp_path_factory: pytest.TempPathFactory) -> RecommendationOutput:
    # One paid call per module; every real test below reads this cached output.
    trace = make_trace(tmp_path_factory.mktemp("trace") / "recommendation.jsonl")
    return recommendation_agent(INPUT, AnthropicFoundry(max_retries=0), trace)


@pytest.mark.slow
@pytest.mark.eval
def test_real_recommendation_agent_complete_case_returns_a_known_decision(
    real_output: RecommendationOutput,
) -> None:
    assert real_output.decision in {"approve", "deny", "refer"}


@pytest.mark.slow
@pytest.mark.eval
def test_real_recommendation_agent_complete_case_gives_at_least_one_reason(
    real_output: RecommendationOutput,
) -> None:
    assert len(real_output.reasons) >= 1
