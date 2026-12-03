import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    FOUNDRY_REPLY,
    OPENAI_REPLY,
    Handler,
    answering,
    complete,
    failing_with,
    foundry_adapter,
    openai_compat_adapter,
    refusing_connection,
    timing_out,
)

from underwriting.foundry import FoundryAdapter
from underwriting.llm import ModelRejected, ModelTimeout, ModelUnavailable, detect_env
from underwriting.openai_compat import OpenAICompatAdapter

Adapter = FoundryAdapter | OpenAICompatAdapter


@dataclass(frozen=True)
class _Kit:
    """What the contract needs to know about one adapter."""

    build: Callable[[Handler], Adapter]  # over a mock transport
    reply: dict[str, Any]  # a 200 reply of "Underwriting", 11 tokens in and 5 out
    model_variable: str  # where the adapter reads its model name
    default: Callable[[], Adapter]  # built from the environment, as the scripts build it
    credentials: dict[str, str]  # fake values the default SDK needs; it makes no request


FOUNDRY = _Kit(
    build=foundry_adapter,
    reply=FOUNDRY_REPLY,
    model_variable="UNDERWRITING_MODEL",
    default=FoundryAdapter,
    credentials={
        "ANTHROPIC_FOUNDRY_API_KEY": "fake",
        "ANTHROPIC_FOUNDRY_BASE_URL": "https://fake.invalid",
    },
)
OPENAI_COMPAT = _Kit(
    build=openai_compat_adapter,
    reply=OPENAI_REPLY,
    model_variable="FALLBACK_MODEL",
    default=OpenAICompatAdapter,
    credentials={"FALLBACK_API_KEY": "fake", "FALLBACK_BASE_URL": "https://fake.invalid"},
)

# A busy or broken host may answer the next attempt; a refused request never will.
RETRYABLE_STATUSES = [408, 409, 429, 500, 503, 529]
REJECTED_STATUSES = [400, 401, 403, 404, 413, 422]

ROOT = Path(__file__).parent.parent

# Each model SDK may be imported by its own adapter and nothing else.
SDK_ADAPTERS = {
    "anthropic": "src/underwriting/foundry.py",
    "openai": "src/underwriting/openai_compat.py",
}
IMPORT_CALLS = {"importlib.import_module", "import_module", "__import__"}


@pytest.fixture(
    params=[pytest.param(FOUNDRY, id="foundry"), pytest.param(OPENAI_COMPAT, id="openai_compat")]
)
def kit(request: pytest.FixtureRequest) -> _Kit:
    return request.param


@pytest.fixture
def fake_credentials(kit: _Kit, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in kit.credentials.items():
        monkeypatch.setenv(name, value)


def _imported_modules(path: Path) -> set[str]:
    # Import statements, and importlib.import_module("x") or __import__("x") with a literal name.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    plain = {alias.name for n in ast.walk(tree) if isinstance(n, ast.Import) for alias in n.names}
    froms = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    dynamic = {
        n.args[0].value
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) in IMPORT_CALLS
        and n.args
        and isinstance(n.args[0], ast.Constant)
        and isinstance(n.args[0].value, str)
    }
    return {name.split(".")[0] for name in plain | froms | dynamic}


# ---------- the adapter contract, for each adapter ----------


def test_adapter_reply_returns_its_text(kit: _Kit) -> None:
    assert complete(kit.build(answering(kit.reply))).text == "Underwriting"


def test_adapter_reply_returns_its_token_counts(kit: _Kit) -> None:
    completion = complete(kit.build(answering(kit.reply)))

    assert (completion.input_tokens, completion.output_tokens) == (11, 5)


def test_adapter_reply_names_the_model_from_the_environment(
    kit: _Kit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(kit.model_variable, "configured-model")

    assert complete(kit.build(answering(kit.reply))).model == "configured-model"


def test_adapter_timeout_raises_model_timeout(kit: _Kit) -> None:
    with pytest.raises(ModelTimeout):
        complete(kit.build(timing_out))


def test_adapter_connection_error_raises_model_unavailable(kit: _Kit) -> None:
    with pytest.raises(ModelUnavailable):
        complete(kit.build(refusing_connection))


@pytest.mark.parametrize("status", RETRYABLE_STATUSES, ids=str)
def test_adapter_retryable_status_raises_model_unavailable(kit: _Kit, status: int) -> None:
    with pytest.raises(ModelUnavailable):
        complete(kit.build(failing_with(status)))


@pytest.mark.parametrize("status", REJECTED_STATUSES, ids=str)
def test_adapter_rejected_status_raises_model_rejected(kit: _Kit, status: int) -> None:
    with pytest.raises(ModelRejected):
        complete(kit.build(failing_with(status)))


@pytest.mark.usefixtures("fake_credentials")
def test_adapter_default_sdk_never_retries(kit: _Kit) -> None:
    # call_llm owns retries and backoff; an SDK retry would hide attempts from the trace.
    assert kit.default().sdk.max_retries == 0


def test_adapter_built_without_its_model_name_raises_naming_the_variable(
    kit: _Kit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(kit.model_variable)

    with pytest.raises(KeyError, match=kit.model_variable):
        kit.build(timing_out)


def test_adapter_outside_ci_is_traced_as_local_live(kit: _Kit) -> None:
    assert detect_env(kit.build(timing_out)) == "local-live"


# ---------- import boundary ----------


@pytest.mark.parametrize(
    "source",
    [
        "import anthropic",
        "from anthropic.types import Message",
        "import importlib\nimportlib.import_module('anthropic')",
        "__import__('anthropic')",
    ],
    ids=["import", "from-import", "import-module", "dunder-import"],
)
def test_import_scan_finds_each_way_of_importing_a_module(tmp_path: Path, source: str) -> None:
    # Guards the boundary test below: an import it cannot see is an import it cannot forbid.
    path = tmp_path / "module.py"
    path.write_text(source, encoding="utf-8")

    assert "anthropic" in _imported_modules(path)


@pytest.mark.parametrize(("sdk", "adapter"), SDK_ADAPTERS.items(), ids=SDK_ADAPTERS.keys())
def test_sdk_importers_under_src_or_scripts_are_only_its_adapter(sdk: str, adapter: str) -> None:
    files = sorted(ROOT.glob("src/**/*.py")) + sorted(ROOT.glob("scripts/*.py"))

    importers = [p.relative_to(ROOT) for p in files if sdk in _imported_modules(p)]

    assert importers == [Path(adapter)]
