"""call_llm makes one call, parses the reply into the output model, and reports tokens."""

import pytest
from fakes import FakeClient
from pydantic import BaseModel

from underwriting.llm import InvalidOutput, call_llm


class Answer(BaseModel):
    verdict: str
    score: int


@pytest.fixture(autouse=True)
def model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")


def test_returns_parsed_output_and_token_counts_from_one_call() -> None:
    client = FakeClient('{"verdict": "approve", "score": 7}', input_tokens=11, output_tokens=5)

    result = call_llm(client, system="sys", user="usr", output_model=Answer, max_tokens=64)

    assert result.output == Answer(verdict="approve", score=7)
    assert (result.input_tokens, result.output_tokens) == (11, 5)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["max_tokens"] == 64
    assert call["timeout"] == 30.0
    assert call["system"] == "sys"
    assert call["messages"] == [{"role": "user", "content": "usr"}]


@pytest.mark.parametrize(
    "reply",
    ["not json", '{"verdict": "approve"}'],
    ids=["not-json", "schema-invalid"],
)
def test_rejects_reply_that_is_not_valid_output(reply: str) -> None:
    with pytest.raises(InvalidOutput):
        call_llm(FakeClient(reply), system="sys", user="usr", output_model=Answer, max_tokens=64)


def test_fails_loudly_without_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNDERWRITING_MODEL")
    with pytest.raises(KeyError):
        call_llm(FakeClient("{}"), system="sys", user="usr", output_model=Answer, max_tokens=64)
