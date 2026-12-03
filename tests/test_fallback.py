import pytest
from conftest import FakeClient, connection_error, named, timeout
from pydantic import BaseModel
from structlog.testing import capture_logs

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
from underwriting.tracing import StageTrace, read_trace

pytestmark = pytest.mark.usefixtures("fake_model_name")

GOOD = '{"verdict": "approve"}'
QWEN = "qwen-test"
THREE_TIMEOUTS = (timeout(), timeout(), timeout())
THREE_CONNECTION_ERRORS = (connection_error(), connection_error(), connection_error())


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
def both_failed(trace: StageTrace, backoff_waits: list[float]) -> AgentFailure:
    client = FallbackClient(
        FakeClient(*THREE_TIMEOUTS), FakeClient(*THREE_CONNECTION_ERRORS, model=QWEN)
    )
    with pytest.raises(AgentFailure) as raised:
        _ask(client, trace, backoff_waits.append)
    return raised.value


# ---------- call_llm with a fallback ----------


def test_call_llm_primary_failing_three_times_returns_the_fallback_answer(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FallbackClient(FakeClient(*THREE_TIMEOUTS), FakeClient(GOOD, model=QWEN))

    assert _ask(client, trace, backoff_waits.append) == Answer(verdict="approve")


def test_call_llm_primary_answering_never_calls_the_fallback(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    fallback = FakeClient(model=QWEN)  # no replies: a call would raise

    _ask(FallbackClient(FakeClient(timeout(), GOOD), fallback), trace, backoff_waits.append)

    assert fallback.calls == []


def test_call_llm_fallback_answer_traces_attempt_four_with_the_fallback_model(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FallbackClient(FakeClient(*THREE_TIMEOUTS), FakeClient(GOOD, model=QWEN))

    _ask(client, trace, backoff_waits.append)

    assert [(e.attempt, e.status, e.model) for e in read_trace(trace.path)] == [
        (1, "timeout", "test-model"),
        (2, "timeout", "test-model"),
        (3, "timeout", "test-model"),
        (4, "ok", QWEN),
    ]


def test_call_llm_both_failing_traces_attempts_four_to_six_with_the_fallback_model(
    both_failed: AgentFailure, trace: StageTrace
) -> None:
    fallback_entries = read_trace(trace.path)[3:]

    assert [(e.attempt, e.status, e.model) for e in fallback_entries] == [
        (4, "error", QWEN),
        (5, "error", QWEN),
        (6, "error", QWEN),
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
    client = FallbackClient(FakeClient(*THREE_TIMEOUTS), FakeClient(GOOD, model=QWEN))

    with capture_logs() as events:
        _ask(client, trace, backoff_waits.append)

    (event,) = named(events, "llm_fallback")
    assert (event["log_level"], event["failed_model"], event["fallback_model"]) == (
        "warning", "test-model", QWEN,
    )  # fmt: skip
    assert event["error"].startswith("ModelTimeout: Request timed out")


# ---------- with_fallback ----------


def test_with_fallback_flag_unset_returns_the_primary_without_building_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UNDERWRITING_FALLBACK", raising=False)
    primary = FakeClient()

    assert with_fallback(primary, _never_built) is primary


@pytest.mark.parametrize("value", ["", "0", "true"], ids=["empty", "zero", "true"])
def test_with_fallback_flag_not_one_returns_the_primary(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("UNDERWRITING_FALLBACK", value)
    primary = FakeClient()

    assert with_fallback(primary, _never_built) is primary


def test_with_fallback_flag_one_pairs_the_primary_with_the_built_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNDERWRITING_FALLBACK", "1")
    primary, fallback = FakeClient(), FakeClient(model=QWEN)

    assert with_fallback(primary, lambda: fallback) == FallbackClient(primary, fallback)


# ---------- detect_env ----------


def test_detect_env_fallback_client_follows_the_primary() -> None:
    live = FakeClient(model=QWEN)
    live.live = True

    assert detect_env(FallbackClient(FakeClient(), live)) == "local-fake"
