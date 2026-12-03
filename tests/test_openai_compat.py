import json
from typing import Any

import httpx2
import pytest
from conftest import FALLBACK_TEST_MODEL, OPENAI_REPLY, answering, complete, openai_compat_adapter

from underwriting.llm import ModelUnavailable

# The adapter contract both adapters share is in test_adapters.py; this file holds what only
# the OpenAI-compatible adapter does.


def _with_choice(**changes: object) -> dict[str, Any]:
    # OPENAI_REPLY with its one choice changed, such as its finish_reason or message.
    return OPENAI_REPLY | {"choices": [OPENAI_REPLY["choices"][0] | changes]}


# ---------- OpenAICompatAdapter.complete ----------


@pytest.mark.parametrize(
    ("finish_reason", "stop_reason"),
    [("length", "max_tokens"), ("content_filter", "refusal"), ("stop", "stop")],
    ids=["length", "content_filter", "stop"],
)
def test_openai_compat_adapter_finish_reason_maps_to_the_port_stop_reason(
    finish_reason: str, stop_reason: str
) -> None:
    adapter = openai_compat_adapter(answering(_with_choice(finish_reason=finish_reason)))

    assert complete(adapter).stop_reason == stop_reason


def test_openai_compat_adapter_reply_without_content_returns_empty_text() -> None:
    message = {"role": "assistant", "content": None}

    adapter = openai_compat_adapter(answering(_with_choice(message=message)))

    assert complete(adapter).text == ""


def test_openai_compat_adapter_reply_without_usage_counts_zero_tokens() -> None:
    completion = complete(openai_compat_adapter(answering(OPENAI_REPLY | {"usage": None})))

    assert (completion.input_tokens, completion.output_tokens) == (0, 0)


def test_openai_compat_adapter_reply_without_choices_raises_model_unavailable() -> None:
    adapter = openai_compat_adapter(answering(OPENAI_REPLY | {"choices": []}))

    with pytest.raises(ModelUnavailable, match="no choices"):
        complete(adapter)


def test_openai_compat_adapter_sends_the_system_prompt_as_the_first_message() -> None:
    sent: list[httpx2.Request] = []
    expected = {
        "model": FALLBACK_TEST_MODEL,
        "max_tokens": 64,
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
    }

    complete(openai_compat_adapter(answering(OPENAI_REPLY, sent)))

    (request,) = sent
    assert json.loads(request.content) == expected
