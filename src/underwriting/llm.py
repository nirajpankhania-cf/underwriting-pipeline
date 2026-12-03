"""The one door to the model: every call is retried with backoff, parsed and traced per attempt."""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Generic, Protocol, TypeAlias, TypeVar

import structlog
from pydantic import BaseModel, ValidationError

from underwriting.tracing import Env, StageTrace

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = (1.0, 2.0)  # wait after attempt 1, then after attempt 2
TIMEOUT_SECONDS = 30.0

log = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)
Sleep: TypeAlias = Callable[[float], None]  # waits between attempts; tests pass a fake


class ModelTimeout(Exception):
    """The call exceeded its timeout."""


class ModelUnavailable(Exception):
    """The model could not be reached, or answered with a status that may clear, such as 503."""


class ModelRejected(Exception):
    """The host refused the request itself, such as a bad key. Another attempt cannot help."""


def status_failure(status: int, message: str) -> ModelRejected | ModelUnavailable:
    """What an adapter raises for an error status.

    Below 500 the request itself was refused, except a request timeout (408), a conflict (409)
    or a rate limit (429), which can clear on a later attempt.
    """
    if status < 500 and status not in (408, 409, 429):
        return ModelRejected(message)
    return ModelUnavailable(message)


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    stop_reason: str | None = None  # "max_tokens" or "refusal" fail the gate


class ModelClient(Protocol):
    """The port every model sits behind.

    An adapter raises ModelTimeout, ModelUnavailable or ModelRejected.
    """

    @property
    def model(self) -> str: ...  # traced on every attempt, including one that raised

    @property
    def live(self) -> bool: ...  # True when calls leave the machine

    def complete(
        self, *, system: str, user: str, max_tokens: int, timeout: float
    ) -> Completion: ...


@dataclass(frozen=True)
class FallbackClient:
    """A primary model, and a second one that gets its own attempts when the primary's fail."""

    primary: ModelClient
    fallback: ModelClient


LLMClient: TypeAlias = ModelClient | FallbackClient


def with_fallback(primary: ModelClient, make_fallback: Callable[[], ModelClient]) -> LLMClient:
    """The primary alone unless UNDERWRITING_FALLBACK=1. The fallback is only built when on."""
    flag = os.environ.get("UNDERWRITING_FALLBACK", "")
    if flag not in ("", "0", "1"):
        raise ValueError(f"UNDERWRITING_FALLBACK must be 0 or 1, not {flag!r}")
    if flag != "1":
        return primary
    return FallbackClient(primary, make_fallback())


class InvalidOutput(Exception):
    """The reply was not JSON, or the JSON did not fit the output model."""


class AgentFailure(Exception):
    """Every attempt failed, or one was rejected. The orchestrator turns this into an escalation."""

    def __init__(self, attempts: int, error: str, *, rejected: bool = False) -> None:
        super().__init__(f"failed after {attempts} attempts: {error}")
        self.attempts = attempts
        self.error = error
        self.rejected = rejected  # the host refused the request: no other model is tried


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    output: T
    input_tokens: int
    output_tokens: int


def detect_env(client: LLMClient) -> Env:
    """Which environment a trace entry belongs to, so only real calls count as cost."""
    if os.environ.get("CI"):
        return "ci"
    primary = client.primary if isinstance(client, FallbackClient) else client
    if primary.live:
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

    A timeout, an unavailable model, or a reply that fails validation is a failed attempt.
    When the last attempt fails, a FallbackClient's second model gets attempts 4 to 6.
    When those fail too, or there is no fallback, raises AgentFailure. A rejected request
    raises AgentFailure at once: no retry, no wait and no fallback.
    """

    def ask(model_client: ModelClient, attempt: int) -> LLMResult[T]:
        return _attempt(
            model_client,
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

    if not isinstance(client, FallbackClient):
        return _with_retries(partial(ask, client), first=1, sleep=sleep)
    try:
        return _with_retries(partial(ask, client.primary), first=1, sleep=sleep)
    except AgentFailure as failure:
        if failure.rejected:
            raise
        log.warning(
            "llm_fallback",
            failed_model=client.primary.model,
            fallback_model=client.fallback.model,
            error=failure.error,
        )
        return _with_retries(partial(ask, client.fallback), first=MAX_ATTEMPTS + 1, sleep=sleep)


def _with_retries(ask: Callable[[int], LLMResult[T]], *, first: int, sleep: Sleep) -> LLMResult[T]:
    """Up to MAX_ATTEMPTS calls to one model, numbered from `first`, with backoff between them."""
    attempt, last = first, first + MAX_ATTEMPTS - 1
    while True:
        try:
            return ask(attempt)
        except ModelRejected as exc:
            raise AgentFailure(attempt, _describe(exc), rejected=True) from exc
        except (ModelTimeout, ModelUnavailable, InvalidOutput) as exc:
            if attempt == last:
                raise AgentFailure(attempt, _describe(exc)) from exc
            wait = BACKOFF_SECONDS[attempt - first]
            log.warning("llm_retry", attempt=attempt, error=type(exc).__name__, wait_s=wait)
            sleep(wait)
            attempt += 1


def _attempt(
    client: ModelClient,
    *,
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
        model=client.model,
        prompt_version=prompt_version,
        input=user,
        source_ids=source_ids,
        attempt=attempt,
    ) as span:
        try:
            reply = client.complete(
                system=system, user=user, max_tokens=max_tokens, timeout=timeout
            )
        except (ModelTimeout, ModelUnavailable, ModelRejected) as exc:
            span.status = "timeout" if isinstance(exc, ModelTimeout) else "error"
            raise
        span.input_tokens = reply.input_tokens
        span.output_tokens = reply.output_tokens
        span.output = reply.text
        try:
            output = _parse(reply, output_model, context)
        except InvalidOutput as exc:
            span.status = "invalid_output"
            log.warning("gate_failed", error=_first_line(str(exc)))
            raise
        span.status = "ok"
    return LLMResult(output, span.input_tokens, span.output_tokens)


def _parse(reply: Completion, output_model: type[T], context: dict[str, Any] | None) -> T:
    """The validation gate: a whole reply, not refused, that is JSON fitting the output model.

    One markdown fence around the JSON is dropped; the trace keeps the reply as it came.
    """
    if reply.stop_reason == "max_tokens":
        raise InvalidOutput("reply truncated at max_tokens")
    if reply.stop_reason == "refusal":
        raise InvalidOutput("model refused")
    try:
        return output_model.model_validate(json.loads(_unfenced(reply.text)), context=context)
    except json.JSONDecodeError as exc:  # names a position in the reply, never its text
        raise InvalidOutput(str(exc)) from exc
    except ValidationError as exc:
        raise InvalidOutput(_field_errors(exc)) from exc


def _field_errors(exc: ValidationError) -> str:
    """Each failed field's path and message, never its value: a value can be applicant data."""
    fields = [(".".join(map(str, e["loc"])) or exc.title, e["msg"]) for e in exc.errors()]
    return "; ".join(f"{path}: {message}" for path, message in fields)


def _unfenced(text: str) -> str:
    """The reply without one ```json or ``` line before it and one ``` line after it."""
    lines = text.strip().splitlines()
    if lines[:1] in (["```json"], ["```"]):
        lines = lines[1:]
    if lines[-1:] == ["```"]:
        lines = lines[:-1]
    return "\n".join(lines)


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {_first_line(str(exc))}"


def _first_line(text: str) -> str:
    return text.partition("\n")[0]
