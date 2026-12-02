"""call_llm makes one call, parses the reply into the output model, and traces the attempt."""

import pytest
from fakes import FakeClient
from pydantic import BaseModel

from underwriting.llm import InvalidOutput, call_llm, detect_env
from underwriting.tracing import StageTrace, read_trace


class Answer(BaseModel):
    verdict: str
    score: int


@pytest.fixture(autouse=True)
def model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")


def ask(client: FakeClient, trace: StageTrace) -> Answer:
    result = call_llm(
        client,
        system="sys",
        user="usr",
        output_model=Answer,
        max_tokens=64,
        trace=trace,
        prompt_version="answer-v1",
    )
    return result.output


def test_returns_parsed_output_and_token_counts_from_one_call(trace: StageTrace) -> None:
    client = FakeClient('{"verdict": "approve", "score": 7}', input_tokens=11, output_tokens=5)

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
    ask(FakeClient('{"verdict": "approve", "score": 7}', input_tokens=11, output_tokens=5), trace)

    (entry,) = read_trace(trace.path)
    assert entry == trace.entries[0]
    assert entry.status == "ok"
    assert entry.error is None
    assert entry.input == "usr"
    assert entry.output == '{"verdict": "approve", "score": 7}'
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
def test_rejects_reply_that_is_not_valid_output(trace: StageTrace, reply: str) -> None:
    with pytest.raises(InvalidOutput):
        ask(FakeClient(reply), trace)


def test_invalid_reply_is_traced_as_a_failed_attempt(trace: StageTrace) -> None:
    with pytest.raises(InvalidOutput):
        ask(FakeClient("not json"), trace)

    (entry,) = read_trace(trace.path)
    assert entry.status == "invalid_output"
    assert entry.output == "not json"
    assert entry.state_writes is None
    assert entry.error
    assert entry.tokens_used == 30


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
