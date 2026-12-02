"""The one door to the model: one call, reply parsed into a Pydantic model."""

import json
import os
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from anthropic.types import Message, MessageParam
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class _Messages(Protocol):
    def create(
        self,
        *,
        model: str,
        max_tokens: int,
        system: str,
        messages: list[MessageParam],
        timeout: float,
    ) -> Message: ...


class LLMClient(Protocol):
    """What call_llm needs from a client. AnthropicFoundry and the test fake both fit."""

    @property
    def messages(self) -> _Messages: ...


class InvalidOutput(Exception):
    """The reply was not JSON, or the JSON did not fit the output model."""


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    output: T
    input_tokens: int
    output_tokens: int


def call_llm(
    client: LLMClient,
    *,
    system: str,
    user: str,
    output_model: type[T],
    max_tokens: int,
    timeout: float = 30.0,
) -> LLMResult[T]:
    """Make one model call and return its parsed output with token counts."""
    response = client.messages.create(
        model=os.environ["UNDERWRITING_MODEL"],
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        timeout=timeout,
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    try:
        output = output_model.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise InvalidOutput(str(exc)) from exc
    return LLMResult(output, response.usage.input_tokens, response.usage.output_tokens)
