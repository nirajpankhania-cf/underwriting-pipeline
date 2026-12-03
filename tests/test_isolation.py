import os
import socket

import pytest
from conftest import FALLBACK_TEST_MODEL, ISOLATED_PREFIXES, TEST_MODEL, NetworkBlocked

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
