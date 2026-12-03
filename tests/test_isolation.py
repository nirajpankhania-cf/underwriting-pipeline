import os
import socket

import pytest
from conftest import (
    FALLBACK_TEST_MODEL,
    ISOLATED_PREFIXES,
    TEST_MODEL,
    NetworkBlocked,
    missing_variables,
)

# ---------- fast_test_isolation ----------


def test_fast_test_isolation_socket_connect_raises_network_blocked() -> None:
    with pytest.raises(NetworkBlocked), socket.socket() as sock:
        sock.connect(("127.0.0.1", 9))


def test_fast_test_isolation_name_lookup_raises_network_blocked() -> None:
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("example.com", 443)


def test_fast_test_isolation_leaves_only_the_two_fake_model_names() -> None:
    names = sorted(name for name in os.environ if name.startswith(ISOLATED_PREFIXES))

    assert names == ["FALLBACK_MODEL", "UNDERWRITING_MODEL"]


@pytest.mark.parametrize(
    ("variable", "model"),
    [("UNDERWRITING_MODEL", TEST_MODEL), ("FALLBACK_MODEL", FALLBACK_TEST_MODEL)],
    ids=["primary", "fallback"],
)
def test_fast_test_isolation_names_the_fake_model(variable: str, model: str) -> None:
    assert os.environ[variable] == model


def test_fast_test_isolation_hides_ci() -> None:
    assert "CI" not in os.environ


# ---------- missing_variables (the eval skip rule) ----------


def test_missing_variables_foundry_without_key_or_endpoint_names_both() -> None:
    # The isolation fixture leaves the fake model name, so only the key and endpoint are missing.
    assert missing_variables(fallback=False) == [
        "ANTHROPIC_FOUNDRY_API_KEY",
        "ANTHROPIC_FOUNDRY_RESOURCE or ANTHROPIC_FOUNDRY_BASE_URL",
    ]


def test_missing_variables_foundry_with_a_base_url_needs_no_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://fake.invalid")

    assert missing_variables(fallback=False) == []


def test_missing_variables_foundry_without_model_name_names_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "fake")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "fake")
    monkeypatch.delenv("UNDERWRITING_MODEL")

    assert missing_variables(fallback=False) == ["UNDERWRITING_MODEL"]


def test_missing_variables_fallback_without_credentials_names_them() -> None:
    assert missing_variables(fallback=True) == ["FALLBACK_API_KEY", "FALLBACK_BASE_URL"]
