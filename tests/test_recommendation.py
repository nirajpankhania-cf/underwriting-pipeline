"""recommendation_agent decides a hand-written intake, findings and risk triple in one call."""

import json
from datetime import date

import pytest
from anthropic import AnthropicFoundry
from dotenv import load_dotenv
from fakes import FakeClient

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

CITED_IDS = ["claims-001", "loc-SW1A"]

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

CANNED_REPLY = """{
  "decision": "approve",
  "reasons": ["No claims in five years.", "The overall risk score of 25 is low."],
  "conditions": ["Vehicle kept in a locked garage overnight."]
}"""

EXPECTED = RecommendationOutput(
    decision="approve",
    reasons=["No claims in five years.", "The overall risk score of 25 is low."],
    conditions=["Vehicle kept in a locked garage overnight."],
)


@pytest.fixture
def fake_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")


def test_recommends_from_one_call(fake_model_name: None, trace: StageTrace) -> None:
    client = FakeClient(CANNED_REPLY)

    output = recommendation_agent(INPUT, client, trace)

    assert output == EXPECTED
    assert len(client.calls) == 1
    (message,) = client.calls[0]["messages"]
    sent = json.loads(message["content"])
    assert set(sent) == {"intake", "findings", "risk"}
    assert sent["intake"]["applicant"]["full_name"] == "Priya Shah"
    assert len(sent["findings"]) == 2
    assert sent["risk"]["overall_score"] == 25


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        CANNED_REPLY.replace('"approve"', '"maybe"'),
        CANNED_REPLY.replace(
            '["No claims in five years.", "The overall risk score of 25 is low."]', "[]"
        ),
    ],
    ids=["not-json", "decision-maybe", "empty-reasons"],
)
def test_rejects_reply_that_is_not_valid_recommendation(
    fake_model_name: None, trace: StageTrace, reply: str, backoff_waits: list[float]
) -> None:
    client = FakeClient(reply, reply, reply)
    with pytest.raises(AgentFailure):
        recommendation_agent(INPUT, client, trace, sleep=backoff_waits.append)


def test_missing_field_forces_refer(fake_model_name: None, trace: StageTrace) -> None:
    output = recommendation_agent(INCOMPLETE_INPUT, FakeClient(CANNED_REPLY), trace)

    assert output.decision == "refer"
    assert output.reasons[:2] == EXPECTED.reasons
    assert "policy.annual_mileage" in output.reasons[-1]
    assert output.conditions == EXPECTED.conditions


def test_trace_entry_is_ok_and_cites_the_findings_records(
    fake_model_name: None, trace: StageTrace
) -> None:
    recommendation_agent(INPUT, FakeClient(CANNED_REPLY), trace)

    (entry,) = read_trace(trace.path)
    assert entry.status == "ok"
    assert entry.error is None
    assert entry.source_ids == CITED_IDS
    assert entry.prompt_version == PROMPT_VERSION


@pytest.mark.slow
@pytest.mark.eval
def test_live_model_recommends_complete_case(trace: StageTrace) -> None:
    load_dotenv()
    client = AnthropicFoundry(max_retries=0)

    output = recommendation_agent(INPUT, client, trace)

    print(output)
    (entry,) = trace.entries
    print(f"input_tokens={entry.input_tokens} output_tokens={entry.output_tokens}")
    assert output.decision in {"approve", "deny", "refer"}
    assert len(output.reasons) >= 1
