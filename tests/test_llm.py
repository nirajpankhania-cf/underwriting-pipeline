import pytest
from conftest import FakeClient, connection_error, rejected, timeout
from pydantic import BaseModel, ValidationInfo, model_validator

from underwriting.llm import (
    BACKOFF_SECONDS,
    MAX_ATTEMPTS,
    AgentFailure,
    Completion,
    ModelUnavailable,
    Sleep,
    call_llm,
    detect_env,
)
from underwriting.tracing import StageTrace, TraceEntry, read_trace

# Every test here uses a fake client, so the whole module runs under the fake model name.
pytestmark = pytest.mark.usefixtures("fake_model_name")

GOOD = '{"verdict": "approve", "score": 7}'

# The ok entry a single good reply (11 in, 5 out) writes, minus timestamp and duration_ms.
OK_ENTRY = {
    "trace_id": "trace-test",
    "case_id": "case-test",
    "step": "test",
    "agent": "test_agent",
    "input": "usr",
    "input_source": ["raw_application"],
    "output": GOOD,
    "state_writes": "test",
    "tokens_used": 16,
    "input_tokens": 11,
    "output_tokens": 5,
    "cost_usd": None,
    "attempt": 1,
    "status": "ok",
    "error": None,
    "model": "test-model",
    "prompt_version": "answer-v1",
    "source_ids": [],
    "env": "local-fake",
}


class Answer(BaseModel):
    verdict: str
    score: int


ANSWER = Answer(verdict="approve", score=7)  # what GOOD parses to

# GOOD text that ended for a reason the gate refuses, so only the stop reason can fail it.
TRUNCATED = Completion(GOOD, 10, 20, "test-model", stop_reason="max_tokens")
REFUSED = Completion(GOOD, 10, 20, "test-model", stop_reason="refusal")
# GOOD inside one markdown fence, as models often send it unasked.
FENCED = [
    pytest.param(f"```json\n{GOOD}\n```", id="json-fence"),
    pytest.param(f"```\n{GOOD}\n```", id="bare-fence"),
    pytest.param(f"\n```json\n{GOOD}\n```\n", id="fence-between-newlines"),
]
FENCED_TWICE = f"```json\n```json\n{GOOD}\n```\n```"

# Three failed attempts, each of a different kind.
MIXED_FAILURES = (timeout(), connection_error(), "not json")

# Replies that are valid JSON but not an object, so they cannot fit any output model.
NOT_OBJECTS = [
    pytest.param("[1, 2]", id="list"),
    pytest.param('"approve"', id="string"),
    pytest.param("7", id="number"),
    pytest.param("null", id="null"),
]

CUT_SHORT = [
    pytest.param(TRUNCATED, "InvalidOutput: reply truncated at max_tokens", id="max_tokens"),
    pytest.param(REFUSED, "InvalidOutput: model refused", id="refusal"),
]


class CheckedAnswer(Answer):
    # The gate needs a value only the caller knows, passed to call_llm as context.
    @model_validator(mode="after")
    def verdict_is_allowed(self, info: ValidationInfo) -> "CheckedAnswer":
        allowed = info.context["allowed"] if info.context else []
        if self.verdict not in allowed:
            raise ValueError(f"verdict {self.verdict!r} is not one of {allowed}")
        return self


def _ask(client: FakeClient, trace: StageTrace, sleep: Sleep) -> Answer:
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


def _ask_checked(
    client: FakeClient, trace: StageTrace, allowed: list[str], sleep: Sleep
) -> CheckedAnswer:
    return call_llm(
        client,
        system="sys",
        user="usr",
        output_model=CheckedAnswer,
        max_tokens=64,
        trace=trace,
        prompt_version="answer-v1",
        context={"allowed": allowed},
        sleep=sleep,
    ).output


def _statuses(trace: StageTrace) -> list[str]:
    return [entry.status for entry in read_trace(trace.path)]


@pytest.fixture
def invalid_entries(
    trace: StageTrace, backoff_waits: list[float], fake_model_name: None
) -> list[TraceEntry]:
    # Three replies that are not JSON; the raise itself is checked by its own tests.
    with pytest.raises(AgentFailure):
        _ask(FakeClient("not json", "not json", "not json"), trace, backoff_waits.append)
    return read_trace(trace.path)


@pytest.fixture
def three_timeouts(
    trace: StageTrace, backoff_waits: list[float], fake_model_name: None
) -> FakeClient:
    client = FakeClient(timeout(), timeout(), timeout())
    with pytest.raises(AgentFailure):
        _ask(client, trace, backoff_waits.append)
    return client


# ---------- call_llm ----------


def test_call_llm_good_reply_returns_parsed_output(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    assert _ask(FakeClient(GOOD), trace, backoff_waits.append) == ANSWER


def test_call_llm_good_reply_returns_token_counts(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(GOOD, input_tokens=11, output_tokens=5)

    result = call_llm(
        client,
        system="sys",
        user="usr",
        output_model=Answer,
        max_tokens=64,
        trace=trace,
        prompt_version="answer-v1",
        sleep=backoff_waits.append,
    )

    assert (result.input_tokens, result.output_tokens) == (11, 5)


def test_call_llm_good_reply_calls_client_once_with_full_request(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(GOOD)
    expected = {"system": "sys", "user": "usr", "max_tokens": 64, "timeout": 30.0}

    _ask(client, trace, backoff_waits.append)

    assert client.calls == [expected]


def test_call_llm_good_reply_writes_one_ok_entry(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    _ask(FakeClient(GOOD, input_tokens=11, output_tokens=5), trace, backoff_waits.append)

    (entry,) = read_trace(trace.path)

    assert entry.model_dump(exclude={"timestamp", "duration_ms"}) == OK_ENTRY


def test_call_llm_good_reply_file_entry_matches_in_memory_entry(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    _ask(FakeClient(GOOD), trace, backoff_waits.append)

    assert read_trace(trace.path) == trace.entries


@pytest.mark.parametrize(
    "reply", ["not json", '{"verdict": "approve"}'], ids=["not-json", "schema-invalid"]
)
def test_call_llm_three_invalid_replies_raises_agent_failure(
    trace: StageTrace, backoff_waits: list[float], reply: str
) -> None:
    with pytest.raises(AgentFailure):
        _ask(FakeClient(reply, reply, reply), trace, backoff_waits.append)


@pytest.mark.parametrize(
    "reply", ["not json", '{"verdict": "approve"}'], ids=["not-json", "schema-invalid"]
)
def test_call_llm_three_invalid_replies_reports_three_attempts_of_invalid_output(
    trace: StageTrace, backoff_waits: list[float], reply: str
) -> None:
    with pytest.raises(AgentFailure) as raised:
        _ask(FakeClient(reply, reply, reply), trace, backoff_waits.append)

    assert raised.value.attempts == 3
    assert str(raised.value).startswith("failed after 3 attempts: InvalidOutput: ")


def test_call_llm_three_invalid_replies_traces_three_invalid_output_attempts(
    invalid_entries: list[TraceEntry],
) -> None:
    attempts = [(entry.attempt, entry.status) for entry in invalid_entries]
    assert attempts == [(1, "invalid_output"), (2, "invalid_output"), (3, "invalid_output")]


def test_call_llm_invalid_reply_traces_output_without_state_writes(
    invalid_entries: list[TraceEntry],
) -> None:
    assert [(entry.output, entry.state_writes) for entry in invalid_entries] == [
        ("not json", None)
    ] * 3


def test_call_llm_invalid_reply_traces_gate_error(invalid_entries: list[TraceEntry]) -> None:
    assert {entry.error for entry in invalid_entries} == {
        "InvalidOutput: Expecting value: line 1 column 1 (char 0)"
    }


def test_call_llm_three_invalid_replies_bills_every_attempt(
    invalid_entries: list[TraceEntry],
) -> None:
    # 30 tokens per attempt (the FakeClient default), billed whether or not the gate passed
    assert sum(entry.tokens_used for entry in invalid_entries) == 90


@pytest.mark.usefixtures("invalid_entries")
def test_call_llm_three_invalid_replies_waits_one_then_two_seconds(
    backoff_waits: list[float],
) -> None:
    assert backoff_waits == [1.0, 2.0]


def test_call_llm_timeout_then_good_reply_returns_parsed_output(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(timeout(), GOOD)

    assert _ask(client, trace, backoff_waits.append) == ANSWER


def test_call_llm_timeout_then_good_reply_calls_client_twice(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(timeout(), GOOD)

    _ask(client, trace, backoff_waits.append)

    assert len(client.calls) == 2


def test_call_llm_timeout_then_good_reply_traces_timeout_then_ok(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    _ask(FakeClient(timeout(), GOOD), trace, backoff_waits.append)

    traced = [
        (entry.attempt, entry.status, entry.state_writes, entry.output, entry.tokens_used)
        for entry in read_trace(trace.path)
    ]

    assert traced == [(1, "timeout", None, None, 0), (2, "ok", "test", GOOD, 30)]


def test_call_llm_timeout_traces_error_with_exception_name(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    _ask(FakeClient(timeout(), GOOD), trace, backoff_waits.append)

    first, _ = read_trace(trace.path)

    assert str(first.error).startswith("ModelTimeout: Request timed out")


def test_call_llm_timeout_then_good_reply_waits_once(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    _ask(FakeClient(timeout(), GOOD), trace, backoff_waits.append)

    assert backoff_waits == [1.0]


def test_call_llm_connection_error_then_good_reply_returns_parsed_output(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(connection_error(), GOOD)

    assert _ask(client, trace, backoff_waits.append) == ANSWER


def test_call_llm_connection_error_then_good_reply_traces_error_then_ok(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    _ask(FakeClient(connection_error(), GOOD), trace, backoff_waits.append)

    traced = [(entry.status, entry.error) for entry in read_trace(trace.path)]

    assert traced == [("error", "ModelUnavailable: Connection error."), ("ok", None)]


def test_call_llm_two_failures_then_good_reply_returns_parsed_output(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(timeout(), connection_error(), GOOD)

    assert _ask(client, trace, backoff_waits.append) == ANSWER


def test_call_llm_two_failures_then_good_reply_traces_ok_on_attempt_three(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    _ask(FakeClient(timeout(), connection_error(), GOOD), trace, backoff_waits.append)

    assert [(e.attempt, e.status) for e in read_trace(trace.path)] == [
        (1, "timeout"), (2, "error"), (3, "ok"),
    ]  # fmt: skip


def test_call_llm_mixed_failures_raise_agent_failure_naming_the_last(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure) as raised:
        _ask(FakeClient(*MIXED_FAILURES), trace, backoff_waits.append)

    assert raised.value.attempts == 3
    assert raised.value.error.startswith("InvalidOutput: ")


def test_call_llm_mixed_failures_trace_each_attempt_with_its_own_status(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure):
        _ask(FakeClient(*MIXED_FAILURES), trace, backoff_waits.append)

    assert _statuses(trace) == ["timeout", "error", "invalid_output"]


@pytest.mark.parametrize("reply", NOT_OBJECTS)
def test_call_llm_json_that_is_not_an_object_fails_the_gate(
    trace: StageTrace, backoff_waits: list[float], reply: str
) -> None:
    with pytest.raises(AgentFailure):
        _ask(FakeClient(reply, reply, reply), trace, backoff_waits.append)


def test_call_llm_json_that_is_not_an_object_reports_the_output_model(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    # The error has no field path to name, so it names the model the reply had to fit.
    with pytest.raises(AgentFailure) as raised:
        _ask(FakeClient("[1]", "[1]", "[1]"), trace, backoff_waits.append)

    assert raised.value.error.startswith("InvalidOutput: Answer: ")


def test_call_llm_three_timeouts_raises_agent_failure_naming_the_timeout(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure) as raised:
        _ask(FakeClient(timeout(), timeout(), timeout()), trace, backoff_waits.append)

    assert raised.value.attempts == 3
    assert raised.value.error.startswith("ModelTimeout: Request timed out")


def test_call_llm_three_timeouts_calls_client_three_times(three_timeouts: FakeClient) -> None:
    assert len(three_timeouts.calls) == 3


@pytest.mark.usefixtures("three_timeouts")
def test_call_llm_three_timeouts_traces_three_timeout_attempts(trace: StageTrace) -> None:
    assert _statuses(trace) == ["timeout", "timeout", "timeout"]


@pytest.mark.usefixtures("three_timeouts")
def test_call_llm_three_timeouts_waits_one_then_two_seconds(backoff_waits: list[float]) -> None:
    assert backoff_waits == [1.0, 2.0]


def test_call_llm_multiline_error_reports_only_its_first_line(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    # An SDK error can carry the response body on later lines, which may quote the request.
    error = ModelUnavailable("Error code: 503\nbody quoting the request")

    with pytest.raises(AgentFailure) as raised:
        _ask(FakeClient(error, error, error), trace, backoff_waits.append)

    assert raised.value.error == "ModelUnavailable: Error code: 503"


def test_call_llm_rejected_request_raises_agent_failure_after_one_attempt(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure) as raised:
        _ask(FakeClient(rejected(), GOOD), trace, backoff_waits.append)

    assert raised.value.attempts == 1
    assert raised.value.error.startswith("ModelRejected: ")


def test_call_llm_rejected_request_calls_client_once(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(rejected(), GOOD)  # a retry would get GOOD and succeed

    with pytest.raises(AgentFailure):
        _ask(client, trace, backoff_waits.append)

    assert len(client.calls) == 1


def test_call_llm_rejected_request_never_waits(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure):
        _ask(FakeClient(rejected(), GOOD), trace, backoff_waits.append)

    assert backoff_waits == []


def test_call_llm_rejected_request_traces_one_error_attempt(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure):
        _ask(FakeClient(rejected(), GOOD), trace, backoff_waits.append)

    assert _statuses(trace) == ["error"]


def test_call_llm_rejected_after_a_timeout_stops_at_attempt_two(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure) as raised:
        _ask(FakeClient(timeout(), rejected(), GOOD), trace, backoff_waits.append)

    assert raised.value.attempts == 2


@pytest.mark.parametrize("reply", FENCED)
def test_call_llm_fenced_reply_returns_parsed_output(
    trace: StageTrace, backoff_waits: list[float], reply: str
) -> None:
    assert _ask(FakeClient(reply), trace, backoff_waits.append) == ANSWER


def test_call_llm_fenced_reply_traces_the_raw_reply(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    fenced = f"```json\n{GOOD}\n```"

    _ask(FakeClient(fenced), trace, backoff_waits.append)

    assert [entry.output for entry in read_trace(trace.path)] == [fenced]


def test_call_llm_reply_fenced_twice_fails_the_gate(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure):
        _ask(FakeClient(FENCED_TWICE, FENCED_TWICE, FENCED_TWICE), trace, backoff_waits.append)


@pytest.mark.parametrize(("reply", "error"), CUT_SHORT)
def test_call_llm_reply_cut_short_three_times_raises_agent_failure_naming_why(
    trace: StageTrace, backoff_waits: list[float], reply: Completion, error: str
) -> None:
    with pytest.raises(AgentFailure) as raised:
        _ask(FakeClient(reply, reply, reply), trace, backoff_waits.append)

    assert raised.value.error == error


@pytest.mark.parametrize(("reply", "error"), CUT_SHORT)
def test_call_llm_reply_cut_short_then_good_reply_returns_parsed_output(
    trace: StageTrace, backoff_waits: list[float], reply: Completion, error: str
) -> None:
    assert _ask(FakeClient(reply, GOOD), trace, backoff_waits.append) == ANSWER


def test_call_llm_truncated_reply_traces_invalid_output_with_its_text_plus_tokens(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    _ask(FakeClient(TRUNCATED, GOOD), trace, backoff_waits.append)

    first, _ = read_trace(trace.path)

    assert (first.status, first.output, first.tokens_used) == ("invalid_output", GOOD, 30)


def test_call_llm_context_allowing_the_verdict_passes_the_gate(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    answer = _ask_checked(FakeClient(GOOD), trace, ["approve"], backoff_waits.append)

    assert answer.verdict == "approve"


def test_call_llm_context_rejecting_the_verdict_raises_agent_failure(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure):
        _ask_checked(FakeClient(GOOD, GOOD, GOOD), trace, ["deny"], backoff_waits.append)


def test_call_llm_context_rejecting_the_verdict_traces_invalid_output(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure):
        _ask_checked(FakeClient(GOOD, GOOD, GOOD), trace, ["deny"], backoff_waits.append)

    assert _statuses(trace) == ["invalid_output", "invalid_output", "invalid_output"]


def test_call_llm_without_model_name_raises_key_error(
    monkeypatch: pytest.MonkeyPatch, trace: StageTrace, backoff_waits: list[float]
) -> None:
    monkeypatch.delenv("UNDERWRITING_MODEL")

    with pytest.raises(KeyError):
        _ask(FakeClient("{}"), trace, backoff_waits.append)


def test_call_llm_without_model_name_writes_no_trace(
    monkeypatch: pytest.MonkeyPatch, trace: StageTrace, backoff_waits: list[float]
) -> None:
    monkeypatch.delenv("UNDERWRITING_MODEL")

    with pytest.raises(KeyError):
        _ask(FakeClient("{}"), trace, backoff_waits.append)

    assert not trace.path.exists()


# ---------- retry settings ----------


def test_backoff_seconds_holds_one_wait_per_gap_between_attempts() -> None:
    assert len(BACKOFF_SECONDS) == MAX_ATTEMPTS - 1


# ---------- detect_env ----------


def test_detect_env_fake_client_outside_ci_is_local_fake() -> None:
    assert detect_env(FakeClient("{}")) == "local-fake"


def test_detect_env_fake_client_in_ci_is_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CI", "true")

    assert detect_env(FakeClient("{}")) == "ci"
