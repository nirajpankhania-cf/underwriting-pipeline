"""The one door to the model: every call is retried with backoff, parsed and traced per attempt."""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeAlias, TypeVar

import structlog
from anthropic import AnthropicFoundry, APIConnectionError, APITimeoutError
from anthropic.types import Message, MessageParam
from pydantic import BaseModel, ValidationError

from underwriting.tracing import Env, StageTrace

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (1.0, 2.0)  # wait after attempt 1, then after attempt 2
TIMEOUT_SECONDS = 30.0

log = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)
Sleep: TypeAlias = Callable[[float], None]  # waits between attempts; tests pass a fake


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


class _ClientWithMessages(Protocol):
    """What call_llm needs from a client: a messages resource. The test fake fits."""

    @property
    def messages(self) -> _Messages: ...


# AnthropicFoundry fits the protocol too, but its messages is a cached_property, which pyright
# does not match against a protocol member. So the real client is named here instead.
LLMClient: TypeAlias = AnthropicFoundry | _ClientWithMessages


class ModelTimeout(Exception):
    """The call exceeded its timeout."""


class ModelUnavailable(Exception):
    """The connection to the model failed."""


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class ModelClient(Protocol):
    """The port every model sits behind. An adapter raises ModelTimeout or ModelUnavailable."""

    @property
    def model(self) -> str: ...  # traced on every attempt, including one that raised

    @property
    def live(self) -> bool: ...  # True when calls leave the machine

    def complete(
        self, *, system: str, user: str, max_tokens: int, timeout: float
    ) -> Completion: ...


class InvalidOutput(Exception):
    """The reply was not JSON, or the JSON did not fit the output model."""


class AgentFailure(Exception):
    """Every attempt failed. The orchestrator turns this into an escalation."""

    def __init__(self, attempts: int, error: str) -> None:
        super().__init__(f"failed after {attempts} attempts: {error}")
        self.attempts = attempts
        self.error = error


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
    context: dict[str, Any] | None = None,
    timeout: float = TIMEOUT_SECONDS,
    sleep: Sleep = time.sleep,
) -> LLMResult[T]:
    """Call the model up to MAX_ATTEMPTS times with backoff and return its parsed output.

    A timeout, a connection error, or a reply that fails validation is a failed attempt.
    When the last attempt fails too, raises AgentFailure.
    """
    model = os.environ["UNDERWRITING_MODEL"]
    attempt = 0
    while True:
        attempt += 1
        try:
            return _attempt(
                client,
                model=model,
                attempt=attempt,
                system=system,
                user=user,
                output_model=output_model,
                max_tokens=max_tokens,
                trace=trace,
                prompt_version=prompt_version,
                source_ids=source_ids or [],
                context=context,
                timeout=timeout,
            )
        except (APIConnectionError, InvalidOutput) as exc:
            error = f"{type(exc).__name__}: {_first_line(str(exc))}"
            if attempt == MAX_ATTEMPTS:
                raise AgentFailure(attempt, error) from exc
            wait = BACKOFF_SECONDS[attempt - 1]
            log.warning("llm_retry", attempt=attempt, error=type(exc).__name__, wait_s=wait)
            sleep(wait)


def _attempt(
    client: LLMClient,
    *,
    model: str,
    attempt: int,
    system: str,
    user: str,
    output_model: type[T],
    max_tokens: int,
    trace: StageTrace,
    prompt_version: str,
    source_ids: list[str],
    context: dict[str, Any] | None,
    timeout: float,
) -> LLMResult[T]:
    """One model call, traced whether it succeeds or raises."""
    with trace.attempt(
        model=model,
        prompt_version=prompt_version,
        input=user,
        source_ids=source_ids,
        attempt=attempt,
    ) as span:
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=timeout,
            )
        except APIConnectionError as exc:
            span.status = "timeout" if isinstance(exc, APITimeoutError) else "error"
            raise
        span.input_tokens = response.usage.input_tokens
        span.output_tokens = response.usage.output_tokens
        span.output = "".join(block.text for block in response.content if block.type == "text")
        try:
            output = output_model.model_validate(json.loads(span.output), context=context)
        except (json.JSONDecodeError, ValidationError) as exc:
            span.status = "invalid_output"
            log.warning("gate_failed", error=_first_line(str(exc)))
            raise InvalidOutput(str(exc)) from exc
        span.status = "ok"
    return LLMResult(output, span.input_tokens, span.output_tokens)


def _first_line(text: str) -> str:
    return text.partition("\n")[0]
