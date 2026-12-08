import json
import os
from pathlib import Path

import pytest
from conftest import (
    APPLICATION,
    COMPLETE_INTAKE_REPLY,
    INTAKE_REPLY,
    PRIYA,
    FakeClient,
    make_trace,
)

from underwriting.agents.intake import SYSTEM_PROMPT, intake_agent
from underwriting.costs import BUDGET
from underwriting.foundry import FoundryAdapter
from underwriting.llm import AgentFailure, detect_env
from underwriting.openai_compat import OpenAICompatAdapter
from underwriting.state import IntakeInput, IntakeOutput
from underwriting.tracing import StageTrace

INVALID_REPLIES = {
    "not-json": "not json",
    "unknown-missing-field": INTAKE_REPLY.replace("policy.annual_mileage", "policy.mileage"),
    "name-not-on-the-form": INTAKE_REPLY.replace("Priya Shah", "Marcus Bell"),
    "date-of-birth-not-on-the-form": INTAKE_REPLY.replace("1988-03-14", "1961-05-02"),
    "postcode-not-on-the-form": INTAKE_REPLY.replace("SW1A 1AA", "EX2 4QL"),
    "make-not-on-the-form": INTAKE_REPLY.replace("Toyota", "Lexus"),
    "licence-years-not-on-the-form": INTAKE_REPLY.replace(
        '"licence_years": 12', '"licence_years": 30'
    ),
    "mileage-the-form-omits": COMPLETE_INTAKE_REPLY,
    "another-cover-than-the-form-asks-for": INTAKE_REPLY.replace(
        '"comprehensive"', '"third_party"'
    ),
}

# Priya's details under other field names and nesting: the gate may not assume a form's layout.
OTHER_LAYOUT = {
    "people": [{"who": "  priya   SHAH ", "born": "1988-03-14", "lives": "sw1a  1aa", "held": 12}],
    "car": ["TOYOTA", "corolla", 2020, 14500.0],
    "wants": "Comprehensive",
}

# A form that asks for no cover at all, and wordings a form may use for each cover.
NO_COVER_APPLICATION = {"applicant": APPLICATION["applicant"], "vehicle": APPLICATION["vehicle"]}
COVER_WORDINGS = [
    ("third party only", "third_party"),
    ("Third-Party", "third_party"),
    ("third_party_fire_theft", "third_party_fire_theft"),
    ("TPFT", "third_party_fire_theft"),
    ("Fully  Comp", "comprehensive"),
]

# True equals 1 in Python: a yes on the form must not stand in for a licence held one year.
YES_NO_APPLICATION = APPLICATION | {"garaged_overnight": True}
ONE_LICENCE_YEAR_REPLY = INTAKE_REPLY.replace('"licence_years": 12', '"licence_years": 1')

# A form that gives no name or date of birth, and the reply that says so.
ANONYMOUS_APPLICATION = {"vehicle": APPLICATION["vehicle"], "cover": "comprehensive"}
ANONYMOUS_REPLY = """{
  "applicant": {"full_name": null, "date_of_birth": null, "licence_years": null, "postcode": null},
  "vehicle": {"make": "Toyota", "model": "Corolla", "year": 2020, "estimated_value": 14500},
  "policy": {"coverage": "comprehensive", "annual_mileage": null},
  "missing_fields": ["applicant.full_name", "applicant.date_of_birth", "applicant.licence_years",
                     "applicant.postcode", "policy.annual_mileage"]
}"""


@pytest.fixture(scope="module")
def real_intake(tmp_path_factory: pytest.TempPathFactory) -> IntakeOutput:
    # One real call per module; the slow tests below each read one fact from it.
    client = FoundryAdapter()
    trace = make_trace(tmp_path_factory.mktemp("trace") / "intake.jsonl", detect_env(client))
    return intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)


# ---------- intake_agent ----------


def test_intake_agent_valid_reply_returns_parsed_output(trace: StageTrace) -> None:
    client = FakeClient(INTAKE_REPLY)

    output = intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert output == PRIYA


def test_intake_agent_sends_application_as_json_user_message(trace: StageTrace) -> None:
    client = FakeClient(INTAKE_REPLY)

    intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert client.calls[0]["user"] == json.dumps(APPLICATION)


def test_intake_agent_sends_its_system_prompt(trace: StageTrace) -> None:
    client = FakeClient(INTAKE_REPLY)

    intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert client.calls[0]["system"] == SYSTEM_PROMPT
    assert client.calls[0]["system"].startswith("You are the intake step")


def test_intake_agent_max_tokens_leaves_room_for_its_output_budget(trace: StageTrace) -> None:
    # A cap under the docs/DESIGN.md budget would cut a normal reply short.
    client = FakeClient(INTAKE_REPLY)

    intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert client.calls[0]["max_tokens"] >= BUDGET["intake"].output_tokens


@pytest.mark.parametrize("reply", INVALID_REPLIES.values(), ids=INVALID_REPLIES.keys())
def test_intake_agent_three_invalid_replies_raises_agent_failure(
    trace: StageTrace, backoff_waits: list[float], reply: str
) -> None:
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure):
        intake_agent(
            IntakeInput(raw_application=APPLICATION), client, trace, sleep=backoff_waits.append
        )


def test_intake_agent_name_not_on_the_form_fails_without_quoting_the_name(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    reply = INVALID_REPLIES["name-not-on-the-form"]
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure) as failure:
        intake_agent(
            IntakeInput(raw_application=APPLICATION), client, trace, sleep=backoff_waits.append
        )

    assert "applicant.full_name is not on the application" in failure.value.error
    assert "Marcus" not in failure.value.error


def test_intake_agent_postcode_not_on_the_form_fails_without_quoting_the_postcode(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    reply = INVALID_REPLIES["postcode-not-on-the-form"]
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure) as failure:
        intake_agent(
            IntakeInput(raw_application=APPLICATION), client, trace, sleep=backoff_waits.append
        )

    assert "applicant.postcode is not on the application" in failure.value.error
    assert "EX2" not in failure.value.error


def test_intake_agent_number_not_on_the_form_fails_without_quoting_the_number(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    reply = INVALID_REPLIES["licence-years-not-on-the-form"]
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure) as failure:
        intake_agent(
            IntakeInput(raw_application=APPLICATION), client, trace, sleep=backoff_waits.append
        )

    assert "applicant.licence_years is not on the application" in failure.value.error
    assert "30" not in failure.value.error


def test_intake_agent_true_on_the_form_does_not_stand_in_for_the_number_one(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(*[ONE_LICENCE_YEAR_REPLY] * 3)
    data = IntakeInput(raw_application=YES_NO_APPLICATION)

    with pytest.raises(AgentFailure) as failure:
        intake_agent(data, client, trace, sleep=backoff_waits.append)

    assert "applicant.licence_years is not on the application" in failure.value.error


def test_intake_agent_cover_the_form_does_not_ask_for_fails_naming_the_field(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(INTAKE_REPLY, INTAKE_REPLY, INTAKE_REPLY)
    data = IntakeInput(raw_application=NO_COVER_APPLICATION)

    with pytest.raises(AgentFailure) as failure:
        intake_agent(data, client, trace, sleep=backoff_waits.append)

    assert "policy.coverage is not on the application" in failure.value.error


@pytest.mark.parametrize(("wording", "coverage"), COVER_WORDINGS)
def test_intake_agent_known_wording_of_a_cover_passes_the_gate(
    trace: StageTrace, wording: str, coverage: str
) -> None:
    client = FakeClient(INTAKE_REPLY.replace('"comprehensive"', f'"{coverage}"'))
    data = IntakeInput(raw_application=APPLICATION | {"cover": wording})

    output = intake_agent(data, client, trace)

    assert output.policy.coverage == coverage


def test_intake_agent_form_with_another_layout_passes_the_gate(trace: StageTrace) -> None:
    client = FakeClient(INTAKE_REPLY)

    output = intake_agent(IntakeInput(raw_application=OTHER_LAYOUT), client, trace)

    assert output == PRIYA


def test_intake_agent_reply_with_no_identity_passes_the_gate(trace: StageTrace) -> None:
    client = FakeClient(ANONYMOUS_REPLY)

    output = intake_agent(IntakeInput(raw_application=ANONYMOUS_APPLICATION), client, trace)

    assert (output.applicant.full_name, output.applicant.date_of_birth) == (None, None)


# ---------- real model (slow) ----------


@pytest.mark.slow
@pytest.mark.eval
def test_real_intake_agent_copies_full_name(real_intake: IntakeOutput) -> None:
    assert real_intake.applicant.full_name == "Priya Shah"


@pytest.mark.slow
@pytest.mark.eval
def test_real_intake_agent_copies_vehicle_make(real_intake: IntakeOutput) -> None:
    assert real_intake.vehicle.make == "Toyota"


@pytest.mark.slow
@pytest.mark.eval
def test_real_intake_agent_copies_coverage(real_intake: IntakeOutput) -> None:
    assert real_intake.policy.coverage == "comprehensive"


@pytest.mark.slow
@pytest.mark.eval
def test_real_intake_agent_reports_annual_mileage_missing(real_intake: IntakeOutput) -> None:
    assert "policy.annual_mileage" in real_intake.missing_fields


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.fallback
def test_real_intake_agent_on_the_fallback_model_passes_the_gate(tmp_path: Path) -> None:
    client = OpenAICompatAdapter()
    trace = make_trace(tmp_path / "intake.jsonl", detect_env(client))

    output = intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert output.applicant.full_name == "Priya Shah"
    assert trace.entries[-1].model == os.environ["FALLBACK_MODEL"]
