import pytest
from conftest import COMPLETE_PRIYA, RECOMMENDATION_REPLY, FakeClient, make_trace

from underwriting.agents.recommendation import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    recommendation_agent,
)
from underwriting.costs import BUDGET
from underwriting.foundry import FoundryAdapter
from underwriting.llm import AgentFailure, detect_env
from underwriting.state import (
    Finding,
    RecommendationInput,
    RecommendationOutput,
    RiskFactor,
    RiskOutput,
)
from underwriting.tracing import StageTrace, read_trace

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

INPUT = RecommendationInput(intake=COMPLETE_PRIYA, findings=FINDINGS, risk=RISK)

# The record ids the findings cite, unique, in first-seen order.
CITED_IDS = ["claims-001", "loc-SW1A"]

EXPECTED = RecommendationOutput(
    decision="approve",
    reasons=["No claims in five years.", "The overall risk score of 25 is low."],
    conditions=["Vehicle kept in a locked garage overnight."],
)

INVALID_REPLIES = [
    "not json",
    RECOMMENDATION_REPLY.replace('"approve"', '"maybe"'),
    RECOMMENDATION_REPLY.replace(
        '["No claims in five years.", "The overall risk score of 25 is low."]', "[]"
    ),
]
INVALID_IDS = ["not-json", "decision-maybe", "empty-reasons"]


# ---------- recommendation_agent ----------


def test_recommendation_agent_valid_reply_returns_parsed_output(trace: StageTrace) -> None:
    assert recommendation_agent(INPUT, FakeClient(RECOMMENDATION_REPLY), trace) == EXPECTED


def test_recommendation_agent_sends_intake_findings_risk_keys(trace: StageTrace) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert set(client.sent()) == {"intake", "findings", "risk"}


def test_recommendation_agent_sends_applicant_name(trace: StageTrace) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert client.sent()["intake"]["applicant"]["full_name"] == "Priya Shah"


def test_recommendation_agent_sends_every_finding(trace: StageTrace) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert len(client.sent()["findings"]) == len(FINDINGS)


def test_recommendation_agent_sends_overall_risk_score(trace: StageTrace) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert client.sent()["risk"]["overall_score"] == 25


def test_recommendation_agent_sends_its_system_prompt(trace: StageTrace) -> None:
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert client.calls[0]["system"] == SYSTEM_PROMPT
    assert client.calls[0]["system"].startswith("You are the recommendation step")


def test_recommendation_agent_max_tokens_leaves_room_for_its_output_budget(
    trace: StageTrace,
) -> None:
    # A cap under the docs/DESIGN.md budget would cut a normal reply short.
    client = FakeClient(RECOMMENDATION_REPLY)

    recommendation_agent(INPUT, client, trace)

    assert client.calls[0]["max_tokens"] >= BUDGET["recommendation"].output_tokens


@pytest.mark.parametrize("reply", INVALID_REPLIES, ids=INVALID_IDS)
def test_recommendation_agent_three_invalid_replies_raises_agent_failure(
    trace: StageTrace, backoff_waits: list[float], reply: str
) -> None:
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure):
        recommendation_agent(INPUT, client, trace, sleep=backoff_waits.append)


def test_recommendation_agent_valid_reply_traces_ok_with_no_error(trace: StageTrace) -> None:
    recommendation_agent(INPUT, FakeClient(RECOMMENDATION_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert (entry.status, entry.error) == ("ok", None)


def test_recommendation_agent_traces_the_cited_record_ids(trace: StageTrace) -> None:
    recommendation_agent(INPUT, FakeClient(RECOMMENDATION_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert entry.source_ids == CITED_IDS


def test_recommendation_agent_traces_the_prompt_version(trace: StageTrace) -> None:
    recommendation_agent(INPUT, FakeClient(RECOMMENDATION_REPLY), trace)

    (entry,) = read_trace(trace.path)

    assert entry.prompt_version == PROMPT_VERSION


# ---------- real model (slow) ----------


@pytest.fixture(scope="module")
def real_output(tmp_path_factory: pytest.TempPathFactory) -> RecommendationOutput:
    # One paid call per module; every real test below reads this cached output.
    client = FoundryAdapter()
    trace = make_trace(
        tmp_path_factory.mktemp("trace") / "recommendation.jsonl", detect_env(client)
    )
    return recommendation_agent(INPUT, client, trace)


@pytest.mark.slow
@pytest.mark.eval
def test_real_recommendation_agent_complete_low_risk_case_is_not_denied(
    real_output: RecommendationOutput,
) -> None:
    # Nothing missing, no claims and a score of 25: a deny would contradict every input.
    assert real_output.decision != "deny"
