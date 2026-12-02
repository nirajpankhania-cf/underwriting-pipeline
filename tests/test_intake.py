"""intake_agent turns a raw application into an IntakeOutput through one model call."""

import json
from datetime import date

import pytest
from anthropic import AnthropicFoundry
from dotenv import load_dotenv
from fakes import FakeClient

from underwriting.agents.intake import intake_agent
from underwriting.llm import AgentFailure
from underwriting.state import Applicant, IntakeInput, IntakeOutput, PolicyRequest, Vehicle
from underwriting.tracing import StageTrace

APPLICATION = {
    "applicant": {
        "name": "Priya Shah",
        "dob": "1988-03-14",
        "years_licensed": 12,
        "postcode": "SW1A 1AA",
    },
    "vehicle": {"make": "Toyota", "model": "Corolla", "year": 2020, "value_gbp": 14500},
    "cover": "comprehensive",
}

CANNED_REPLY = """{
  "applicant": {"full_name": "Priya Shah", "date_of_birth": "1988-03-14",
                "licence_years": 12, "postcode": "SW1A 1AA"},
  "vehicle": {"make": "Toyota", "model": "Corolla", "year": 2020, "estimated_value": 14500},
  "policy": {"coverage": "comprehensive", "annual_mileage": null},
  "missing_fields": ["policy.annual_mileage"]
}"""

EXPECTED = IntakeOutput(
    applicant=Applicant(
        full_name="Priya Shah",
        date_of_birth=date(1988, 3, 14),
        licence_years=12,
        postcode="SW1A 1AA",
    ),
    vehicle=Vehicle(make="Toyota", model="Corolla", year=2020, estimated_value=14500.0),
    policy=PolicyRequest(coverage="comprehensive", annual_mileage=None),
    missing_fields=["policy.annual_mileage"],
)


@pytest.fixture
def fake_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")


def test_normalises_application_from_one_call(fake_model_name: None, trace: StageTrace) -> None:
    client = FakeClient(CANNED_REPLY)

    output = intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert output == EXPECTED
    assert len(client.calls) == 1
    assert client.calls[0]["messages"] == [{"role": "user", "content": json.dumps(APPLICATION)}]


@pytest.mark.parametrize(
    "reply",
    ["not json", CANNED_REPLY.replace("policy.annual_mileage", "policy.mileage")],
    ids=["not-json", "unknown-missing-field"],
)
def test_rejects_reply_that_is_not_valid_intake(
    fake_model_name: None, trace: StageTrace, reply: str, backoff_waits: list[float]
) -> None:
    client = FakeClient(reply, reply, reply)
    with pytest.raises(AgentFailure):
        intake_agent(
            IntakeInput(raw_application=APPLICATION), client, trace, sleep=backoff_waits.append
        )


@pytest.mark.slow
@pytest.mark.eval
def test_live_model_normalises_the_application(trace: StageTrace) -> None:
    load_dotenv()
    client = AnthropicFoundry(max_retries=0)

    output = intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    print(output)
    assert output.applicant.full_name == "Priya Shah"
    assert output.vehicle.make == "Toyota"
    assert output.policy.coverage == "comprehensive"
    assert "policy.annual_mileage" in output.missing_fields
