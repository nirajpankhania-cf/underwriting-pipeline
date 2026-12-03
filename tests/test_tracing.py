import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import make_trace

from underwriting.tracing import StageTrace, print_trace, read_trace

ZOE = "Zoë Shah"


def _attempt(trace: StageTrace, text: str) -> None:
    with trace.attempt(model="test-model", prompt_version="v1", input=text, source_ids=[]) as span:
        span.output, span.status = text, "ok"


def _failed_attempt(trace: StageTrace) -> None:
    with (  # noqa: PT012 trace.attempt must re-raise what its body raises
        pytest.raises(TimeoutError),
        trace.attempt(model="test-model", prompt_version="v1", input="x", source_ids=[]) as span,
    ):
        span.status = "timeout"
        raise TimeoutError("Request timed out.")


def _attempt_taking(trace: StageTrace, seconds: float) -> None:
    with trace.attempt(model="test-model", prompt_version="v1", input="x", source_ids=[]):
        time.sleep(seconds)  # allow: real elapsed time is what duration_ms measures


def _cut_off_after_one_entry(path: Path) -> None:
    # What a kill in the middle of an append leaves: one whole line, then part of the next.
    _attempt(make_trace(path), "one")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"trace_id": "trace-test", "case_id": "ca')


# ---------- StageTrace.attempt ----------


def test_attempt_writes_a_non_ascii_input_as_utf8(trace: StageTrace) -> None:
    _attempt(trace, ZOE)

    assert json.loads(trace.path.read_text(encoding="utf-8"))["input"] == ZOE


def test_attempt_timestamps_its_start_in_utc(trace: StageTrace) -> None:
    # The real clock, bracketed: a fixed or naive timestamp falls outside or cannot compare.
    before = datetime.now(UTC)
    _attempt(trace, "x")
    after = datetime.now(UTC)

    assert before <= read_trace(trace.path)[0].timestamp <= after


def test_attempt_duration_covers_the_time_spent_inside_it(trace: StageTrace) -> None:
    _attempt_taking(trace, 0.02)

    # At least 20 ms passed; 10 leaves room for clock granularity and int() truncation.
    assert read_trace(trace.path)[0].duration_ms >= 10


# ---------- read_trace ----------


def test_read_trace_reads_a_utf8_file(tmp_path: Path) -> None:
    written = make_trace(tmp_path / "written.jsonl")
    _attempt(written, ZOE)
    copy = tmp_path / "copy.jsonl"
    copy.write_text(written.entries[0].model_dump_json() + "\n", encoding="utf-8")

    assert read_trace(copy)[0].input == ZOE


def test_read_trace_partial_last_line_raises_naming_the_file_line(tmp_path: Path) -> None:
    path = tmp_path / "cut.jsonl"
    _cut_off_after_one_entry(path)

    with pytest.raises(ValueError, match=f"{re.escape(str(path))} line 2"):
        read_trace(path)


# ---------- print_trace ----------


def test_print_trace_failed_attempt_prints_its_error(
    trace: StageTrace, capsys: pytest.CaptureFixture[str]
) -> None:
    _failed_attempt(trace)

    print_trace(trace.path)

    assert "error: TimeoutError: Request timed out." in capsys.readouterr().out.splitlines()


def test_print_trace_ok_attempt_prints_no_error_line(
    trace: StageTrace, capsys: pytest.CaptureFixture[str]
) -> None:
    _attempt(trace, "x")

    print_trace(trace.path)

    assert "error:" not in capsys.readouterr().out


def test_tracing_run_as_a_module_prints_the_named_trace(trace: StageTrace) -> None:
    # python -m underwriting.tracing <file>, as a user reads a trace from the shell.
    _attempt(trace, ZOE)
    command = [sys.executable, "-m", "underwriting.tracing", str(trace.path)]

    shown = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True)

    assert f"input:\n{ZOE}" in shown.stdout
