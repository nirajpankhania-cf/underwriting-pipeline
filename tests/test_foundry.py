import ast
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AnthropicFoundry

from underwriting.foundry import FoundryAdapter
from underwriting.llm import Completion, ModelRejected, ModelTimeout, ModelUnavailable, detect_env

pytestmark = pytest.mark.usefixtures("fake_model_name")

Handler = Callable[[httpx2.Request], httpx2.Response]

ROOT = Path(__file__).parent.parent

# Each model SDK may be imported by its own adapter and nothing else.
SDK_ADAPTERS = {
    "anthropic": "src/underwriting/foundry.py",
    "openai": "src/underwriting/openai_compat.py",
}

# What Foundry returns for a reply split over two text blocks, 11 tokens in and 5 out.
REPLY: dict[str, Any] = {
    "id": "msg_fake",
    "type": "message",
    "role": "assistant",
    "model": "test-model",
    "content": [{"type": "text", "text": "Under"}, {"type": "text", "text": "writing"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 11, "output_tokens": 5},
}

# A busy or broken host may answer the next attempt; a refused request never will.
RETRYABLE_STATUSES = [408, 409, 429, 500, 529]
REJECTED_STATUSES = [400, 401, 403, 404, 413, 422]


def _adapter(handler: Handler) -> FoundryAdapter:
    # A real SDK client whose requests go to `handler` instead of the network.
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    sdk = AnthropicFoundry(
        api_key="fake", base_url="https://fake.invalid", max_retries=0, http_client=http
    )
    return FoundryAdapter(sdk)


def _complete(adapter: FoundryAdapter) -> Completion:
    return adapter.complete(system="sys", user="usr", max_tokens=64, timeout=30.0)


def _answer(sent: list[httpx2.Request]) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, json=REPLY)

    return handler


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    plain = {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
    froms = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    return {name.split(".")[0] for name in plain | froms}


def _time_out(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("timed out", request=request)


def _refuse(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


def _reply(body: dict[str, Any]) -> Handler:
    return lambda request: httpx2.Response(200, json=body)


def _status(status: int) -> Handler:
    return lambda request: httpx2.Response(status, json={"error": "refused"})


# ---------- FoundryAdapter ----------


def test_foundry_adapter_built_without_its_model_name_raises_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UNDERWRITING_MODEL")

    with pytest.raises(KeyError, match="UNDERWRITING_MODEL"):
        _adapter(_refuse)


def test_foundry_adapter_default_sdk_never_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fake credentials: building the client makes no request.
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://fake.invalid")
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_RESOURCE", raising=False)

    assert FoundryAdapter().sdk.max_retries == 0


# ---------- FoundryAdapter.complete ----------


def test_foundry_adapter_reply_returns_joined_text_with_tokens_plus_model() -> None:
    expected = Completion("Underwriting", 11, 5, "test-model", stop_reason="end_turn")

    assert _complete(_adapter(_answer([]))) == expected


def test_foundry_adapter_reply_with_a_thinking_block_returns_only_the_text() -> None:
    thinking = {"type": "thinking", "thinking": "Weighing the score.", "signature": "sig"}
    content = [thinking, {"type": "text", "text": "Underwriting"}]

    assert _complete(_adapter(_reply(REPLY | {"content": content}))).text == "Underwriting"


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"], ids=str)
def test_foundry_adapter_reply_cut_short_carries_its_stop_reason(stop_reason: str) -> None:
    adapter = _adapter(_reply(REPLY | {"stop_reason": stop_reason}))

    assert _complete(adapter).stop_reason == stop_reason


def test_foundry_adapter_sends_the_request_with_one_user_message() -> None:
    sent: list[httpx2.Request] = []
    expected = {
        "model": "test-model",
        "max_tokens": 64,
        "system": "sys",
        "messages": [{"role": "user", "content": "usr"}],
    }

    _complete(_adapter(_answer(sent)))

    (request,) = sent
    assert json.loads(request.content) == expected


def test_foundry_adapter_timeout_raises_model_timeout() -> None:
    with pytest.raises(ModelTimeout):
        _complete(_adapter(_time_out))


def test_foundry_adapter_connection_error_raises_model_unavailable() -> None:
    with pytest.raises(ModelUnavailable):
        _complete(_adapter(_refuse))


@pytest.mark.parametrize("status", RETRYABLE_STATUSES, ids=str)
def test_foundry_adapter_retryable_status_raises_model_unavailable(status: int) -> None:
    with pytest.raises(ModelUnavailable):
        _complete(_adapter(_status(status)))


@pytest.mark.parametrize("status", REJECTED_STATUSES, ids=str)
def test_foundry_adapter_rejected_status_raises_model_rejected(status: int) -> None:
    with pytest.raises(ModelRejected):
        _complete(_adapter(_status(status)))


# ---------- detect_env ----------


def test_detect_env_foundry_adapter_outside_ci_is_local_live() -> None:
    assert detect_env(_adapter(_answer([]))) == "local-live"


# ---------- import boundary ----------


@pytest.mark.parametrize(("sdk", "adapter"), SDK_ADAPTERS.items(), ids=SDK_ADAPTERS.keys())
def test_sdk_importers_under_src_or_scripts_are_only_its_adapter(sdk: str, adapter: str) -> None:
    files = sorted(ROOT.glob("src/**/*.py")) + sorted(ROOT.glob("scripts/*.py"))

    importers = [p.relative_to(ROOT) for p in files if sdk in _imported_modules(p)]

    assert importers == [Path(adapter)]
