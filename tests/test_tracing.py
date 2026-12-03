import json
import re
from pathlib import Path

import pytest
from conftest import make_trace

from underwriting.tracing import StageTrace, read_trace

ZOE = "Zoë Shah"


def _attempt(trace: StageTrace, text: str) -> None:
    with trace.attempt(model="test-model", prompt_version="v1", input=text, source_ids=[]) as span:
        span.output, span.status = text, "ok"


def _cut_off_after_one_entry(path: Path) -> None:
    # What a kill in the middle of an append leaves: one whole line, then part of the next.
    _attempt(make_trace(path), "one")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"trace_id": "trace-test", "case_id": "ca')


# ---------- StageTrace.attempt ----------


def test_attempt_writes_a_non_ascii_input_as_utf8(trace: StageTrace) -> None:
    _attempt(trace, ZOE)

    assert json.loads(trace.path.read_text(encoding="utf-8"))["input"] == ZOE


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
