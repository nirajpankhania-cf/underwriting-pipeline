import json

import httpx2
import pytest
from conftest import FOUNDRY_REPLY, TEST_MODEL, answering, complete, foundry_adapter

# The adapter contract both adapters share is in test_adapters.py; this file holds what only
# the Foundry adapter does.

# ---------- FoundryAdapter.complete ----------


def test_foundry_adapter_reply_with_a_thinking_block_returns_only_the_text() -> None:
    thinking = {"type": "thinking", "thinking": "Weighing the score.", "signature": "sig"}
    content = [thinking, {"type": "text", "text": "Underwriting"}]

    adapter = foundry_adapter(answering(FOUNDRY_REPLY | {"content": content}))

    assert complete(adapter).text == "Underwriting"


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"], ids=str)
def test_foundry_adapter_reply_cut_short_carries_its_stop_reason(stop_reason: str) -> None:
    adapter = foundry_adapter(answering(FOUNDRY_REPLY | {"stop_reason": stop_reason}))

    assert complete(adapter).stop_reason == stop_reason


def test_foundry_adapter_sends_the_request_with_one_user_message() -> None:
    sent: list[httpx2.Request] = []
    expected = {
        "model": TEST_MODEL,
        "max_tokens": 64,
        "system": "sys",
        "messages": [{"role": "user", "content": "usr"}],
    }

    complete(foundry_adapter(answering(FOUNDRY_REPLY, sent)))

    (request,) = sent
    assert json.loads(request.content) == expected
