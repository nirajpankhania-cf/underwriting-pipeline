"""Outside a terminal, every log line is one JSON object carrying the bound case context."""

import io
import json

import structlog

from underwriting.logging_setup import configure_logging


def test_non_tty_stream_gets_json_lines_with_bound_context() -> None:
    stream = io.StringIO()
    configure_logging(stream)

    with structlog.contextvars.bound_contextvars(case_id="case-001", agent="intake"):
        structlog.get_logger().info("stage_started", tokens=0)

    (line,) = stream.getvalue().splitlines()
    event = json.loads(line)
    assert event["event"] == "stage_started"
    assert event["level"] == "info"
    assert event["case_id"] == "case-001"
    assert event["agent"] == "intake"
    assert event["tokens"] == 0
    assert "timestamp" in event
