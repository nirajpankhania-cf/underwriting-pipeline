"""call_llm parses the reply into the output model, traces each attempt, retries with backoff."""

import pytest
from fakes import FakeClient, connection_error, timeout
from pydantic import BaseModel, ValidationInfo, model_validator

from underwriting.llm import AgentFailure, Sleep, call_llm, detect_env
from underwriting.tracing import StageTrace, read_trace

GOOD = '{"verdict": "approve", "score": 7}'


class Answer(BaseModel):
    verdict: str
    score: int


class CheckedAnswer(Answer):
    """An output model whose gate needs a value only the caller knows, passed as context."""

    @model_validator(mode="after")
    def verdict_is_allowed(self, info: ValidationInfo) -> "CheckedAnswer":
        allowed = info.context["allowed"] if info.context else []
        if self.verdict not in allowed:
            raise ValueError(f"verdict {self.verdict!r} is not one of {allowed}")
        return self


@pytest.fixture(autouse=True)
def model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")


def no_sleep(_: float) -> None:
    pass


def ask(client: FakeClient, trace: StageTrace, sleep: Sleep = no_sleep) -> Answer:
    result = call_llm(
        client,
        system="sys",
        user="usr",
        output_model=Answer,
        max_tokens=64,
        trace=trace,
        prompt_version="answer-v1",
        sleep=sleep,
    )
    return result.output


def test_returns_parsed_output_and_token_counts_from_one_call(trace: StageTrace) -> None:
    client = FakeClient(GOOD, input_tokens=11, output_tokens=5)

    result = call_llm(
        client,
        system="sys",
        user="usr",
        output_model=Answer,
        max_tokens=64,
        trace=trace,
        prompt_version="answer-v1",
    )

    assert result.output == Answer(verdict="approve", score=7)
    assert (result.input_tokens, result.output_tokens) == (11, 5)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["max_tokens"] == 64
    assert call["timeout"] == 30.0
    assert call["system"] == "sys"
    assert call["messages"] == [{"role": "user", "content": "usr"}]


def test_successful_call_writes_one_ok_entry(trace: StageTrace) -> None:
    ask(FakeClient(GOOD, input_tokens=11, output_tokens=5), trace)

    (entry,) = read_trace(trace.path)
    assert entry == trace.entries[0]
    assert entry.status == "ok"
    assert entry.error is None
    assert entry.input == "usr"
    assert entry.output == GOOD
    assert entry.state_writes == "test"
    assert (entry.input_tokens, entry.output_tokens, entry.tokens_used) == (11, 5, 16)
    assert entry.attempt == 1
    assert entry.model == "test-model"
    assert entry.prompt_version == "answer-v1"
    assert entry.source_ids == []


@pytest.mark.parametrize(
    "reply",
    ["not json", '{"verdict": "approve"}'],
    ids=["not-json", "schema-invalid"],
)
def test_three_invalid_replies_raise_agent_failure(trace: StageTrace, reply: str) -> None:
    with pytest.raises(AgentFailure) as raised:
        ask(FakeClient(reply, reply, reply), trace)

    assert raised.value.attempts == 3
    assert str(raised.value).startswith("failed after 3 attempts: InvalidOutput: ")


def test_invalid_replies_are_traced_as_failed_attempts_with_backoff(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    with pytest.raises(AgentFailure):
        ask(FakeClient("not json", "not json", "not json"), trace, backoff_waits.append)

    entries = read_trace(trace.path)
    assert [entry.attempt for entry in entries] == [1, 2, 3]
    assert {entry.status for entry in entries} == {"invalid_output"}
    assert {entry.output for entry in entries} == {"not json"}
    assert {entry.state_writes for entry in entries} == {None}
    assert all(entry.error for entry in entries)
    assert sum(entry.tokens_used for entry in entries) == 90  # failed attempts are billed too
    assert backoff_waits == [1.0, 2.0]


def test_timeout_then_success_recovers_and_traces_both_attempts(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(timeout(), GOOD)

    assert ask(client, trace, backoff_waits.append) == Answer(verdict="approve", score=7)

    assert len(client.calls) == 2
    first, second = read_trace(trace.path)
    assert (first.attempt, first.status, first.state_writes) == (1, "timeout", None)
    assert (first.output, first.tokens_used) == (None, 0)
    assert first.error is not None and first.error.startswith("APITimeoutError: ")
    assert (second.attempt, second.status, second.state_writes) == (2, "ok", "test")
    assert backoff_waits == [1.0]


def test_connection_error_is_retried_and_traced_as_error(trace: StageTrace) -> None:
    assert ask(FakeClient(connection_error(), GOOD), trace) == Answer(verdict="approve", score=7)

    first, second = read_trace(trace.path)
    assert (first.status, first.error) == ("error", "APIConnectionError: Connection error.")
    assert second.status == "ok"


def test_three_timeouts_raise_agent_failure_after_two_waits(
    trace: StageTrace, backoff_waits: list[float]
) -> None:
    client = FakeClient(timeout(), timeout(), timeout())

    with pytest.raises(AgentFailure) as raised:
        ask(client, trace, backoff_waits.append)

    assert len(client.calls) == 3
    assert raised.value.attempts == 3
    assert raised.value.error.startswith("APITimeoutError: Request timed out")
    assert backoff_waits == [1.0, 2.0]
    assert [entry.status for entry in read_trace(trace.path)] == ["timeout"] * 3


def test_context_reaches_the_output_model_gate(trace: StageTrace) -> None:
    def ask_checked(client: FakeClient, allowed: list[str]) -> CheckedAnswer:
        return call_llm(
            client,
            system="sys",
            user="usr",
            output_model=CheckedAnswer,
            max_tokens=64,
            trace=trace,
            prompt_version="answer-v1",
            context={"allowed": allowed},
            sleep=no_sleep,
        ).output

    assert ask_checked(FakeClient(GOOD), ["approve"]).verdict == "approve"
    with pytest.raises(AgentFailure):
        ask_checked(FakeClient(GOOD, GOOD, GOOD), ["deny"])
    assert [entry.status for entry in read_trace(trace.path)] == ["ok"] + ["invalid_output"] * 3


def test_fails_loudly_without_model_name(
    monkeypatch: pytest.MonkeyPatch, trace: StageTrace
) -> None:
    monkeypatch.delenv("UNDERWRITING_MODEL")
    with pytest.raises(KeyError):
        ask(FakeClient("{}"), trace)
    assert not trace.path.exists()


def test_detect_env_separates_fake_from_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CI", raising=False)
    assert detect_env(FakeClient("{}")) == "local-fake"
    monkeypatch.setenv("CI", "true")
    assert detect_env(FakeClient("{}")) == "ci"
