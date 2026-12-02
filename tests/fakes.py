"""A stand-in for the Anthropic client that answers calls with canned replies, in order."""

from typing import Any

import httpx2
from anthropic import APIConnectionError, APITimeoutError
from anthropic.types import Message, TextBlock, Usage


def timeout() -> APITimeoutError:
    """What the SDK raises when a call exceeds its timeout."""
    return APITimeoutError(request=httpx2.Request("POST", "https://fake.invalid/v1/messages"))


def connection_error() -> APIConnectionError:
    """What the SDK raises when the connection drops."""
    return APIConnectionError(request=httpx2.Request("POST", "https://fake.invalid/v1/messages"))


class FakeMessages:
    """Mirrors client.messages: records each create() call, then replies or raises as scripted."""

    def __init__(
        self, calls: list[dict[str, Any]], replies: list[str | Exception], usage: Usage
    ) -> None:
        self.calls = calls
        self.replies = replies
        self.usage = usage

    def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        assert self.replies, f"no canned reply left for call {len(self.calls)}"
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Message(
            id="msg_fake",
            type="message",
            role="assistant",
            model=str(kwargs["model"]),
            content=[TextBlock(type="text", text=reply)],
            stop_reason="end_turn",
            stop_sequence=None,
            usage=self.usage,
        )


class FakeClient:
    """Replaces AnthropicFoundry in tests. Each reply (text or exception) is used once, in order."""

    def __init__(
        self, *replies: str | Exception, input_tokens: int = 10, output_tokens: int = 20
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
        self.messages = FakeMessages(self.calls, list(replies), usage)
