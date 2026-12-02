"""A stand-in for the Anthropic client that answers every call with one canned reply."""

from typing import Any

from anthropic.types import Message, TextBlock, Usage


class FakeMessages:
    """Mirrors client.messages: records each create() call and returns a real Message."""

    def __init__(self, calls: list[dict[str, Any]], reply: str, usage: Usage) -> None:
        self.calls = calls
        self.reply = reply
        self.usage = usage

    def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        return Message(
            id="msg_fake",
            type="message",
            role="assistant",
            model=str(kwargs["model"]),
            content=[TextBlock(type="text", text=self.reply)],
            stop_reason="end_turn",
            stop_sequence=None,
            usage=self.usage,
        )


class FakeClient:
    """Replaces AnthropicFoundry in tests. Every call it received is in `calls`."""

    def __init__(self, reply: str, input_tokens: int = 10, output_tokens: int = 20) -> None:
        self.calls: list[dict[str, Any]] = []
        usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
        self.messages = FakeMessages(self.calls, reply, usage)
