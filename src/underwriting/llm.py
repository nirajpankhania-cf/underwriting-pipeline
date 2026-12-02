"""The one door to the model: one call, reply parsed into a Pydantic model, one trace entry."""

import json
import os
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from anthropic import AnthropicFoundry, APITimeoutError
from anthropic.types import Message, MessageParam
from pydantic import BaseModel, ValidationError

from underwriting.tracing import Env, StageTrace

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


def detect_env(client: LLMClient) -> Env:
    """Which environment a trace entry belongs to, so only real calls count as cost."""
    if os.environ.get("CI"):
        return "ci"
    if isinstance(client, AnthropicFoundry):
        return "local-live"
    return "local-fake"


def call_llm(
    client: LLMClient,
    *,
    system: str,
    user: str,
    output_model: type[T],
    max_tokens: int,
    trace: StageTrace,
    prompt_version: str,
    source_ids: list[str] | None = None,
    timeout: float = 30.0,
) -> LLMResult[T]:
    """Make one model call, trace it, and return its parsed output with token counts."""
    model = os.environ["UNDERWRITING_MODEL"]
    with trace.attempt(
        model=model, prompt_version=prompt_version, input=user, source_ids=source_ids or []
    ) as span:
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=timeout,
            )
        except APITimeoutError:
            span.status = "timeout"
            raise
        span.input_tokens = response.usage.input_tokens
        span.output_tokens = response.usage.output_tokens
        span.output = "".join(block.text for block in response.content if block.type == "text")
        try:
            output = output_model.model_validate(json.loads(span.output))
        except (json.JSONDecodeError, ValidationError) as exc:
            span.status = "invalid_output"
            raise InvalidOutput(str(exc)) from exc
        span.status = "ok"
    return LLMResult(output, span.input_tokens, span.output_tokens)
