"""structlog configuration: coloured lines in a terminal, JSON lines otherwise."""

import sys
from typing import TextIO

import structlog


def configure_logging(stream: TextIO = sys.stderr) -> None:
    """Call once from an entry point. Bound case_id, trace_id and agent appear on every line."""
    renderer = (
        structlog.dev.ConsoleRenderer() if stream.isatty() else structlog.processors.JSONRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        logger_factory=structlog.PrintLoggerFactory(stream),
    )
