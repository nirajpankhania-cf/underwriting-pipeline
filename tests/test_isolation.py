import os
import socket

import pytest
from conftest import ISOLATED_PREFIXES, NetworkBlocked

# ---------- fast_test_isolation ----------


def test_fast_test_isolation_socket_connect_raises_network_blocked() -> None:
    with pytest.raises(NetworkBlocked), socket.socket() as sock:
        sock.connect(("127.0.0.1", 9))


def test_fast_test_isolation_name_lookup_raises_network_blocked() -> None:
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("example.com", 443)


def test_fast_test_isolation_hides_every_model_variable() -> None:
    assert [name for name in os.environ if name.startswith(ISOLATED_PREFIXES)] == []


def test_fast_test_isolation_hides_ci() -> None:
    assert "CI" not in os.environ
