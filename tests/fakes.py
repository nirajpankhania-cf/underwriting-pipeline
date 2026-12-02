"""A stand-in for the Anthropic client that answers calls with canned replies, in order."""

from typing import Any

from anthropic.types import Message, TextBlock, Usage


class FakeMessages:
    """Mirrors client.messages: records each create() call and returns a real Message."""

    def __init__(self, calls: list[dict[str, Any]], replies: list[str], usage: Usage) -> None:
        self.calls = calls
        self.replies = replies
        self.usage = usage

    def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        assert self.replies, f"no canned reply left for call {len(self.calls)}"
        return Message(
            id="msg_fake",
            type="message",
            role="assistant",
            model=str(kwargs["model"]),
            content=[TextBlock(type="text", text=self.replies.pop(0))],
            stop_reason="end_turn",
            stop_sequence=None,
            usage=self.usage,
        )


class FakeClient:
    """Replaces AnthropicFoundry in tests. Replies are used once each, in the order given."""

    def __init__(self, *replies: str, input_tokens: int = 10, output_tokens: int = 20) -> None:
        self.calls: list[dict[str, Any]] = []
        usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
        self.messages = FakeMessages(self.calls, list(replies), usage)
