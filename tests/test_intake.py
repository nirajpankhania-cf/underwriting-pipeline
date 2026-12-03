import json
import os
from pathlib import Path

import pytest
from conftest import APPLICATION, INTAKE_REPLY, PRIYA, FakeClient, make_trace

from underwriting.agents.intake import intake_agent
from underwriting.foundry import FoundryAdapter
from underwriting.llm import AgentFailure
from underwriting.openai_compat import OpenAICompatAdapter
from underwriting.state import IntakeInput, IntakeOutput
from underwriting.tracing import StageTrace

INVALID_REPLIES = {
    "not-json": "not json",
    "unknown-missing-field": INTAKE_REPLY.replace("policy.annual_mileage", "policy.mileage"),
}


@pytest.fixture(scope="module")
def real_intake(tmp_path_factory: pytest.TempPathFactory) -> IntakeOutput:
    # One real call per module; the slow tests below each read one fact from it.
    client = FoundryAdapter()
    trace = make_trace(tmp_path_factory.mktemp("trace") / "intake.jsonl")
    return intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)


# ---------- intake_agent ----------


def test_intake_agent_valid_reply_returns_parsed_output(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(INTAKE_REPLY)

    output = intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert output == PRIYA


def test_intake_agent_valid_reply_makes_one_call(fake_model_name: None, trace: StageTrace) -> None:
    client = FakeClient(INTAKE_REPLY)

    intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert len(client.calls) == 1


def test_intake_agent_sends_application_as_json_user_message(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(INTAKE_REPLY)

    intake_agent(IntakeInput(raw_application=APPLICATION), client, trace)

    assert client.calls[0]["user"] == json.dumps(APPLICATION)


@pytest.mark.parametrize("reply", INVALID_REPLIES.values(), ids=INVALID_REPLIES.keys())
def test_intake_agent_three_invalid_replies_raises_agent_failure(
    fake_model_name: None, trace: StageTrace, backoff_waits: list[float], reply: str
) -> None:
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure):
        intake_agent(
            IntakeInput(raw_application=APPLICATION), client, trace, sleep=backoff_waits.append
        )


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
    trace = make_trace(tmp_path / "intake.jsonl")

    output = intake_agent(IntakeInput(raw_application=APPLICATION), OpenAICompatAdapter(), trace)

    assert output.applicant.full_name == "Priya Shah"
    assert trace.entries[-1].model == os.environ["FALLBACK_MODEL"]
