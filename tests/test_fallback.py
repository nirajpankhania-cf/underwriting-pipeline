from pathlib import Path

import pytest
from conftest import (
    COMPLETE_REPLIES,
    RECOMMENDATION_REPLY,
    RISK_REPLY,
    FakeClient,
    connection_error,
    named,
    read_case,
    read_entries,
    rejected,
    run_pipeline,
    timeout,
)
from pydantic import BaseModel
from structlog.testing import capture_logs
from structlog.typing import EventDict

from underwriting.llm import (
    AgentFailure,
    FallbackClient,
    LLMClient,
    ModelClient,
    Sleep,
    call_llm,
    detect_env,
    with_fallback,
)
from underwriting.state import CaseRecord, Escalation
from underwriting.tracing import StageTrace, read_trace

pytestmark = pytest.mark.usefixtures("fake_model_name")

GOOD = '{"verdict": "approve"}'
FALLBACK = "fallback-test"
THREE_TIMEOUTS = (timeout(), timeout(), timeout())
THREE_CONNECTION_ERRORS = (connection_error(), connection_error(), connection_error())

# Primary replies for Priya's complete case, which is approved when the primary answers every
# stage: intake and enrichment answer, risk scoring times out three times. Every stage starts
# on the primary, so recommendation answers from it after a rescue.
RISK_FAILED = (*COMPLETE_REPLIES[:2], *THREE_TIMEOUTS)
RISK_RESCUED = (*RISK_FAILED, RECOMMENDATION_REPLY)
RISK_RETRIED = (*COMPLETE_REPLIES[:2], timeout(), RISK_REPLY, RECOMMENDATION_REPLY)

# The fallback answering after one or two failures of its own, and the attempt it answers on.
FALLBACK_RETRIED = [
    pytest.param((timeout(), GOOD), 5, id="attempt-5"),
    pytest.param((timeout(), timeout(), GOOD), 6, id="attempt-6"),
]

# The primary running out of attempts in each retryable way but a timeout.
PRIMARY_FAILURES = [
    pytest.param(("not json", "not json", "not json"), id="invalid-output"),
    pytest.param(THREE_CONNECTION_ERRORS, id="unavailable"),
]

Run = tuple[CaseRecord, list[EventDict]]


class Answer(BaseModel):
    verdict: str


def _ask(client: LLMClient, trace: StageTrace, sleep: Sleep) -> Answer:
    return call_llm(
        client,
        system="sys",
        user="usr",
        output_model=Answer,
        max_tokens=64,
        trace=trace,
        prompt_version="answer-v1",
        sleep=sleep,
    ).output


def _never_built() -> ModelClient:
    raise AssertionError("the fallback must not be built when the flag is off")


@pytest.fixture
def both_failed(
    trace: StageTrace, backoff_waits: list[float], fake_model_name: None
) -> AgentFailure:
    client = FallbackClient(
        FakeClient(*THREE_TIMEOUTS), FakeClient(*THREE_CONNECTION_ERRORS, model=FALLBACK)
    )
    with pytest.raises(AgentFailure) as raised:
        _ask(client, trace, backoff_waits.append)
    return raised.value


@pytest.fixture
def rescued_case(tmp_path: Path, backoff_waits: list[float], fake_model_name: None) -> Run:
    # Risk scoring fails three times on the primary, then the fallback answers it.
    client = FallbackClient(FakeClient(*RISK_RESCUED), FakeClient(RISK_REPLY, model=FALLBACK))
    return run_pipeline(tmp_path, client, backoff_waits.append)


@pytest.fixture
def unrescued_case(tmp_path: Path, backoff_waits: list[float], fake_model_name: None) -> Run:
    # Risk scoring fails three times on the primary and three more on the fallback.
    client = FallbackClient(
        FakeClient(*RISK_FAILED), FakeClient(*THREE_CONNECTION_ERRORS, model=FALLBACK)
    )
    return run_pipeline(tmp_path, client, backoff_waits.append)


# ---------- call_llm with a fallback ----------


def test_call_llm_primary_failing_three_times_returns_the_fallback_answer(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FallbackClient(FakeClient(*THREE_TIMEOUTS), FakeClient(GOOD, model=FALLBACK))

    assert _ask(client, trace, backoff_waits.append) == Answer(verdict="approve")


def test_call_llm_primary_answering_never_calls_the_fallback(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    fallback = FakeClient(model=FALLBACK)  # no replies: a call would raise

    _ask(FallbackClient(FakeClient(timeout(), GOOD), fallback), trace, backoff_waits.append)

    assert fallback.calls == []


def test_call_llm_primary_rejecting_the_request_never_calls_the_fallback(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    fallback = FakeClient(GOOD, model=FALLBACK)

    with pytest.raises(AgentFailure):
        _ask(FallbackClient(FakeClient(rejected()), fallback), trace, backoff_waits.append)

    assert fallback.calls == []


def test_call_llm_fallback_answer_traces_attempt_four_with_the_fallback_model(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FallbackClient(FakeClient(*THREE_TIMEOUTS), FakeClient(GOOD, model=FALLBACK))

    _ask(client, trace, backoff_waits.append)

    assert [(e.attempt, e.status, e.model) for e in read_trace(trace.path)] == [
        (1, "timeout", "test-model"),
        (2, "timeout", "test-model"),
        (3, "timeout", "test-model"),
        (4, "ok", FALLBACK),
    ]


@pytest.mark.parametrize(("fallback_replies", "attempt"), FALLBACK_RETRIED)
def test_call_llm_fallback_answering_on_its_retry_returns_its_answer(
    trace: StageTrace,
    backoff_waits: list[float],
    fallback_replies: tuple[str | Exception, ...],
    attempt: int,
) -> None:
    fallback = FakeClient(*fallback_replies, model=FALLBACK)

    answer = _ask(
        FallbackClient(FakeClient(*THREE_TIMEOUTS), fallback), trace, backoff_waits.append
    )

    assert answer == Answer(verdict="approve")


@pytest.mark.parametrize(("fallback_replies", "attempt"), FALLBACK_RETRIED)
def test_call_llm_fallback_answering_on_its_retry_traces_the_ok_attempt_number(
    trace: StageTrace,
    backoff_waits: list[float],
    fallback_replies: tuple[str | Exception, ...],
    attempt: int,
) -> None:
    fallback = FakeClient(*fallback_replies, model=FALLBACK)

    _ask(FallbackClient(FakeClient(*THREE_TIMEOUTS), fallback), trace, backoff_waits.append)

    last = read_trace(trace.path)[-1]
    assert (last.attempt, last.status, last.model) == (attempt, "ok", FALLBACK)


@pytest.mark.parametrize("primary_replies", PRIMARY_FAILURES)
def test_call_llm_primary_failing_without_a_timeout_returns_the_fallback_answer(
    trace: StageTrace, backoff_waits: list[float], primary_replies: tuple[str | Exception, ...]
) -> None:
    client = FallbackClient(FakeClient(*primary_replies), FakeClient(GOOD, model=FALLBACK))

    assert _ask(client, trace, backoff_waits.append) == Answer(verdict="approve")


def test_call_llm_both_failing_traces_attempts_four_to_six_with_the_fallback_model(
    both_failed: AgentFailure, trace: StageTrace
) -> None:
    fallback_entries = read_trace(trace.path)[3:]

    assert [(e.attempt, e.status, e.model) for e in fallback_entries] == [
        (4, "error", FALLBACK),
        (5, "error", FALLBACK),
        (6, "error", FALLBACK),
    ]


def test_call_llm_both_failing_raises_after_six_attempts_with_the_fallback_error(
    both_failed: AgentFailure,
) -> None:
    assert (both_failed.attempts, both_failed.error) == (6, "ModelUnavailable: Connection error.")


@pytest.mark.usefixtures("both_failed")
def test_call_llm_both_failing_backs_off_per_model_with_no_wait_before_attempt_four(
    backoff_waits: list[float],
) -> None:
    assert backoff_waits == [1.0, 2.0, 1.0, 2.0]


def test_call_llm_fallback_logs_one_warning_naming_both_models(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FallbackClient(FakeClient(*THREE_TIMEOUTS), FakeClient(GOOD, model=FALLBACK))

    with capture_logs() as events:
        _ask(client, trace, backoff_waits.append)

    (event,) = named(events, "llm_fallback")
    assert (event["log_level"], event["failed_model"], event["fallback_model"]) == (
        "warning", "test-model", FALLBACK,
    )  # fmt: skip
    assert event["error"].startswith("ModelTimeout: Request timed out")


# ---------- run_case with a fallback ----------


def test_run_case_primary_retried_once_never_uses_the_fallback(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    fallback = FakeClient(model=FALLBACK)  # no replies: a call would raise

    record, _ = run_pipeline(
        tmp_path, FallbackClient(FakeClient(*RISK_RETRIED), fallback), backoff_waits.append
    )

    assert (record.fallback_stages, fallback.calls) == ([], [])


def test_run_case_primary_retried_once_approves_the_case(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    fallback = FakeClient(model=FALLBACK)

    record, _ = run_pipeline(
        tmp_path, FallbackClient(FakeClient(*RISK_RETRIED), fallback), backoff_waits.append
    )

    assert record.decision == "approve"


def test_run_case_fallback_answering_risk_scoring_completes_the_case(rescued_case: Run) -> None:
    record, _ = rescued_case

    assert (record.status, record.escalation) == ("completed", None)


def test_run_case_fallback_answering_risk_scoring_refers_the_recommended_approve(
    rescued_case: Run,
) -> None:
    record, _ = rescued_case

    assert (record.decision, record.decision_overrides) == (
        "refer",
        ["a fallback model answered: risk_scoring"],
    )


def test_run_case_fallback_answering_risk_scoring_saves_it_in_fallback_stages(
    rescued_case: Run, tmp_path: Path
) -> None:
    assert read_case(tmp_path).fallback_stages == ["risk_scoring"]


def test_run_case_fallback_answering_traces_each_attempt_with_its_model(
    rescued_case: Run, tmp_path: Path
) -> None:
    entries = read_entries(tmp_path, "risk_scoring")

    assert [(e["attempt"], e["status"], e["model"]) for e in entries] == [
        (1, "timeout", "test-model"),
        (2, "timeout", "test-model"),
        (3, "timeout", "test-model"),
        (4, "ok", FALLBACK),
    ]


def test_run_case_after_a_fallback_answer_the_next_stage_starts_on_the_primary(
    rescued_case: Run, tmp_path: Path
) -> None:
    entries = read_entries(tmp_path, "recommendation")

    assert [(e["attempt"], e["model"]) for e in entries] == [(1, "test-model")]


def test_run_case_fallback_answering_logs_one_llm_fallback_for_the_stage(
    rescued_case: Run,
) -> None:
    _, events = rescued_case

    (event,) = named(events, "llm_fallback")

    assert (event["agent"], event["failed_model"], event["fallback_model"]) == (
        "risk_scoring_agent", "test-model", FALLBACK,
    )  # fmt: skip


def test_run_case_both_failing_records_six_attempts_with_the_fallback_error(
    unrescued_case: Run,
) -> None:
    record, _ = unrescued_case
    expected = Escalation(
        failed_stage="risk_scoring", error="ModelUnavailable: Connection error.", attempts=6
    )

    assert record.escalation == expected


def test_run_case_both_failing_refers_the_case_without_a_risk_score(unrescued_case: Run) -> None:
    record, _ = unrescued_case

    assert (record.status, record.decision, record.risk) == ("escalated", "refer", None)


def test_run_case_both_failing_skips_the_recommendation_stage(unrescued_case: Run) -> None:
    record, _ = unrescued_case

    assert (record.stage_status["recommendation"], record.recommendation) == ("skipped", None)


def test_run_case_both_failing_traces_six_risk_scoring_attempts(
    unrescued_case: Run, tmp_path: Path
) -> None:
    entries = read_entries(tmp_path, "risk_scoring")

    assert [(e["attempt"], e["model"]) for e in entries] == [
        (1, "test-model"), (2, "test-model"), (3, "test-model"),
        (4, FALLBACK), (5, FALLBACK), (6, FALLBACK),
    ]  # fmt: skip


def test_run_case_both_failing_leaves_fallback_stages_empty(
    unrescued_case: Run, tmp_path: Path
) -> None:
    assert read_case(tmp_path).fallback_stages == []


def test_run_case_flag_off_escalates_after_three_attempts_without_calling_the_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backoff_waits: list[float]
) -> None:
    monkeypatch.delenv("UNDERWRITING_FALLBACK", raising=False)
    fallback = FakeClient(model=FALLBACK)
    client = with_fallback(FakeClient(*RISK_FAILED), lambda: fallback)

    record, _ = run_pipeline(tmp_path, client, backoff_waits.append)

    assert record.escalation is not None
    assert (record.escalation.attempts, fallback.calls) == (3, [])


# ---------- with_fallback ----------


def test_with_fallback_flag_unset_returns_the_primary_without_building_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UNDERWRITING_FALLBACK", raising=False)
    primary = FakeClient()

    assert with_fallback(primary, _never_built) is primary


@pytest.mark.parametrize("value", ["", "0"], ids=["empty", "zero"])
def test_with_fallback_flag_off_returns_the_primary(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("UNDERWRITING_FALLBACK", value)
    primary = FakeClient()

    assert with_fallback(primary, _never_built) is primary


@pytest.mark.parametrize("value", ["true", "yes", "2", " 1"], ids=["true", "yes", "two", "space"])
def test_with_fallback_flag_not_zero_or_one_raises_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    # A typo must not quietly turn the fallback off.
    monkeypatch.setenv("UNDERWRITING_FALLBACK", value)

    with pytest.raises(ValueError, match="UNDERWRITING_FALLBACK"):
        with_fallback(FakeClient(), _never_built)


def test_with_fallback_flag_one_pairs_the_primary_with_the_built_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNDERWRITING_FALLBACK", "1")
    primary, fallback = FakeClient(), FakeClient(model=FALLBACK)

    assert with_fallback(primary, lambda: fallback) == FallbackClient(primary, fallback)


# ---------- detect_env ----------


def test_detect_env_fallback_client_follows_the_primary() -> None:
    live = FakeClient(model=FALLBACK)
    live.live = True

    assert detect_env(FallbackClient(FakeClient(), live)) == "local-fake"
