import io
import json
from collections.abc import Iterator
from typing import Any

import pytest
import structlog

from underwriting.logging_setup import configure_logging

BOUND_EVENT = {
    "event": "stage_started",
    "level": "info",
    "case_id": "case-001",
    "agent": "intake",
    "tokens": 0,
}


class _Terminal(io.StringIO):
    """A stream that says it is a terminal, as sys.stderr does in an interactive shell."""

    def isatty(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def default_structlog() -> Iterator[None]:
    # configure_logging changes structlog for the whole process; put it back for later tests.
    yield
    structlog.reset_defaults()


def _log_one_event(stream: io.StringIO) -> str:
    configure_logging(stream)
    with structlog.contextvars.bound_contextvars(case_id="case-001", agent="intake"):
        structlog.get_logger().info("stage_started", tokens=0)
    (line,) = stream.getvalue().splitlines()
    return line


# Outside a terminal, every log line is one JSON object carrying the bound case context.
def _logged_event() -> dict[str, Any]:
    return json.loads(_log_one_event(io.StringIO()))


# ---------- configure_logging ----------


def test_configure_logging_non_tty_stream_writes_json_event_with_bound_context() -> None:
    event = _logged_event()

    # Other keys, such as a logger name, may be added; these must be there.
    assert {key: event.get(key) for key in BOUND_EVENT} == BOUND_EVENT


def test_configure_logging_non_tty_stream_stamps_each_event_with_timestamp() -> None:
    assert "timestamp" in _logged_event()


def test_configure_logging_terminal_writes_a_console_line_not_json() -> None:
    line = _log_one_event(_Terminal())

    with pytest.raises(json.JSONDecodeError):
        json.loads(line)


def test_configure_logging_terminal_line_names_the_event_with_bound_context() -> None:
    line = _log_one_event(_Terminal())

    assert "stage_started" in line
    assert "case-001" in line
    assert "intake" in line
