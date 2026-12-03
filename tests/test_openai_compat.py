import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from openai import OpenAI

from underwriting.llm import Completion, ModelRejected, ModelTimeout, ModelUnavailable, detect_env
from underwriting.openai_compat import OpenAICompatAdapter

Handler = Callable[[httpx2.Request], httpx2.Response]

# What an OpenAI-compatible host returns for one reply, 11 tokens in and 5 out.
REPLY: dict[str, Any] = {
    "id": "chatcmpl-fake",
    "object": "chat.completion",
    "created": 0,
    "model": "fallback-test",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Underwriting"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
}

# A busy or broken host may answer the next attempt; a refused request never will.
RETRYABLE_STATUSES = [408, 409, 429, 500, 503]
REJECTED_STATUSES = [400, 401, 403, 404, 413, 422]


@pytest.fixture(autouse=True)
def fallback_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FALLBACK_MODEL", "fallback-test")
    monkeypatch.delenv("CI", raising=False)


def _adapter(handler: Handler) -> OpenAICompatAdapter:
    # A real SDK client whose requests go to `handler` instead of the network.
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    sdk = OpenAI(api_key="fake", base_url="https://fake.invalid", max_retries=0, http_client=http)
    return OpenAICompatAdapter(sdk)


def _complete(adapter: OpenAICompatAdapter) -> Completion:
    return adapter.complete(system="sys", user="usr", max_tokens=64, timeout=30.0)


def _answer(sent: list[httpx2.Request]) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, json=REPLY)

    return handler


def _time_out(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("timed out", request=request)


def _refuse(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


def _reply(body: dict[str, Any]) -> Handler:
    return lambda request: httpx2.Response(200, json=body)


def _with_choice(**changes: object) -> dict[str, Any]:
    # REPLY with its one choice changed, such as its finish_reason or message.
    return REPLY | {"choices": [REPLY["choices"][0] | changes]}


def _status(status: int) -> Handler:
    return lambda request: httpx2.Response(status, json={"error": "refused"})


# ---------- OpenAICompatAdapter ----------


def test_openai_compat_adapter_built_without_its_model_name_raises_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FALLBACK_MODEL")

    with pytest.raises(KeyError, match="FALLBACK_MODEL"):
        _adapter(_refuse)


def test_openai_compat_adapter_default_sdk_never_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fake credentials: building the client makes no request.
    monkeypatch.setenv("FALLBACK_BASE_URL", "https://fake.invalid")
    monkeypatch.setenv("FALLBACK_API_KEY", "fake")

    assert OpenAICompatAdapter().sdk.max_retries == 0


# ---------- OpenAICompatAdapter.complete ----------


def test_openai_compat_adapter_reply_returns_text_with_tokens_plus_model() -> None:
    expected = Completion("Underwriting", 11, 5, "fallback-test", stop_reason="stop")

    assert _complete(_adapter(_answer([]))) == expected


@pytest.mark.parametrize(
    ("finish_reason", "stop_reason"),
    [("length", "max_tokens"), ("content_filter", "refusal"), ("stop", "stop")],
    ids=["length", "content_filter", "stop"],
)
def test_openai_compat_adapter_finish_reason_maps_to_the_port_stop_reason(
    finish_reason: str, stop_reason: str
) -> None:
    adapter = _adapter(_reply(_with_choice(finish_reason=finish_reason)))

    assert _complete(adapter).stop_reason == stop_reason


def test_openai_compat_adapter_reply_without_content_returns_empty_text() -> None:
    adapter = _adapter(_reply(_with_choice(message={"role": "assistant", "content": None})))

    assert _complete(adapter).text == ""


def test_openai_compat_adapter_reply_without_usage_counts_zero_tokens() -> None:
    adapter = _adapter(_reply(REPLY | {"usage": None}))

    completion = _complete(adapter)

    assert (completion.input_tokens, completion.output_tokens) == (0, 0)


def test_openai_compat_adapter_sends_the_system_prompt_as_the_first_message() -> None:
    sent: list[httpx2.Request] = []
    expected = {
        "model": "fallback-test",
        "max_tokens": 64,
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
    }

    _complete(_adapter(_answer(sent)))

    (request,) = sent
    assert json.loads(request.content) == expected


def test_openai_compat_adapter_timeout_raises_model_timeout() -> None:
    with pytest.raises(ModelTimeout):
        _complete(_adapter(_time_out))


def test_openai_compat_adapter_connection_error_raises_model_unavailable() -> None:
    with pytest.raises(ModelUnavailable):
        _complete(_adapter(_refuse))


@pytest.mark.parametrize("status", RETRYABLE_STATUSES, ids=str)
def test_openai_compat_adapter_retryable_status_raises_model_unavailable(status: int) -> None:
    with pytest.raises(ModelUnavailable):
        _complete(_adapter(_status(status)))


@pytest.mark.parametrize("status", REJECTED_STATUSES, ids=str)
def test_openai_compat_adapter_rejected_status_raises_model_rejected(status: int) -> None:
    with pytest.raises(ModelRejected):
        _complete(_adapter(_status(status)))


def test_openai_compat_adapter_reply_without_choices_raises_model_unavailable() -> None:
    adapter = _adapter(lambda request: httpx2.Response(200, json=REPLY | {"choices": []}))

    with pytest.raises(ModelUnavailable, match="no choices"):
        _complete(adapter)


# ---------- detect_env ----------


def test_detect_env_openai_compat_adapter_outside_ci_is_local_live() -> None:
    assert detect_env(_adapter(_answer([]))) == "local-live"
