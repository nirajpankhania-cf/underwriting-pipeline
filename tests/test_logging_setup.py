import io
import json
from typing import Any

import structlog

from underwriting.logging_setup import configure_logging

BOUND_EVENT = {
    "event": "stage_started",
    "level": "info",
    "case_id": "case-001",
    "agent": "intake",
    "tokens": 0,
}


# Outside a terminal, every log line is one JSON object carrying the bound case context.
def _logged_event() -> dict[str, Any]:
    stream = io.StringIO()
    configure_logging(stream)
    with structlog.contextvars.bound_contextvars(case_id="case-001", agent="intake"):
        structlog.get_logger().info("stage_started", tokens=0)
    (line,) = stream.getvalue().splitlines()
    return json.loads(line)


# ---------- configure_logging ----------


def test_configure_logging_non_tty_stream_writes_json_event_with_bound_context() -> None:
    event = _logged_event()

    # Other keys, such as a logger name, may be added; these must be there.
    assert {key: event.get(key) for key in BOUND_EVENT} == BOUND_EVENT


def test_configure_logging_non_tty_stream_stamps_each_event_with_timestamp() -> None:
    assert "timestamp" in _logged_event()
