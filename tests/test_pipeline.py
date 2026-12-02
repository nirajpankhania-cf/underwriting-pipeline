"""run_case hands intake's output to enrichment through the case record and traces every call."""

import json
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeClient
from structlog.contextvars import merge_contextvars
from structlog.testing import capture_logs
from structlog.typing import EventDict
from test_enrichment import CANNED_REPLY as ENRICHMENT_REPLY
from test_enrichment import PRIYA_RECORD_IDS
from test_intake import APPLICATION, EXPECTED
from test_intake import CANNED_REPLY as INTAKE_REPLY

from underwriting.llm import InvalidOutput
from underwriting.pipeline import run_case
from underwriting.state import CaseRecord
from underwriting.tracing import print_trace

# CLAUDE.md rule 6, in order.
FIELDS = (
    "trace_id", "case_id", "step", "agent", "timestamp", "duration_ms", "input", "input_source",
    "output", "state_writes", "tokens_used", "input_tokens", "output_tokens", "cost_usd", "attempt",
    "status", "error", "model", "prompt_version", "source_ids", "env",
)  # fmt: skip

EVENTS = [
    "case_started",
    "stage_started",
    "stage_completed",
    "stage_started",
    "stage_completed",
    "case_completed",
]


@pytest.fixture(autouse=True)
def fake_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")
    monkeypatch.delenv("CI", raising=False)


def read_entries(tmp_path: Path) -> list[dict[str, Any]]:
    lines = (tmp_path / "traces" / "case-001.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def read_case(tmp_path: Path) -> CaseRecord:
    return CaseRecord.model_validate_json((tmp_path / "cases" / "case-001.json").read_text())


def run(tmp_path: Path, client: FakeClient) -> tuple[CaseRecord, list[EventDict]]:
    with capture_logs(processors=[merge_contextvars]) as events:
        record = run_case(
            "case-001",
            APPLICATION,
            client,
            cases_dir=tmp_path / "cases",
            traces_dir=tmp_path / "traces",
        )
    return record, events


def test_two_stages_write_two_complete_trace_entries(tmp_path: Path) -> None:
    client = FakeClient(INTAKE_REPLY, ENRICHMENT_REPLY, input_tokens=100, output_tokens=40)

    record, _ = run(tmp_path, client)

    intake, enrichment = read_entries(tmp_path)
    for entry in (intake, enrichment):
        assert tuple(entry) == FIELDS
        missing = [name for name, value in entry.items() if value is None]
        assert missing == ["cost_usd", "error"]
        assert entry["trace_id"] == record.trace_id
        assert entry["case_id"] == "case-001"
        assert entry["attempt"] == 1
        assert entry["status"] == "ok"
        assert entry["env"] == "local-fake"
        assert entry["model"] == "test-model"
        assert (entry["input_tokens"], entry["output_tokens"], entry["tokens_used"]) == (
            100,
            40,
            140,
        )
    assert (intake["step"], intake["agent"]) == ("intake", "intake_agent")
    assert (intake["input_source"], intake["state_writes"]) == (["raw_application"], "intake")
    assert (intake["prompt_version"], intake["source_ids"]) == ("intake-v1", [])
    assert (enrichment["step"], enrichment["agent"]) == ("enrichment", "enrichment_agent")
    assert (enrichment["input_source"], enrichment["state_writes"]) == (["intake"], "enrichment")
    assert enrichment["prompt_version"] == "enrichment-v1"
    assert set(enrichment["source_ids"]) == set(PRIYA_RECORD_IDS.values())


def test_enrichment_reads_intake_from_the_saved_case_record(tmp_path: Path) -> None:
    client = FakeClient(INTAKE_REPLY, ENRICHMENT_REPLY)

    record, _ = run(tmp_path, client)

    saved = read_case(tmp_path)
    assert saved == record
    assert saved.intake == EXPECTED
    assert saved.enrichment is not None
    assert {r.source: r.record_id for r in saved.enrichment.records} == PRIYA_RECORD_IDS
    assert saved.stage_status == {
        "intake": "ok",
        "enrichment": "ok",
        "risk_scoring": "pending",
        "recommendation": "pending",
    }
    assert saved.status == "in_progress"
    assert saved.decision is None
    assert saved.risk is None and saved.recommendation is None
    sent_to_enrichment = json.loads(client.calls[1]["messages"][0]["content"])
    assert sent_to_enrichment["intake"] == EXPECTED.model_dump(mode="json")


def test_log_events_run_in_order_and_carry_the_case_ids(tmp_path: Path) -> None:
    record, events = run(tmp_path, FakeClient(INTAKE_REPLY, ENRICHMENT_REPLY))

    assert [event["event"] for event in events] == EVENTS
    for event in events:
        assert event["case_id"] == "case-001"
        assert event["trace_id"] == record.trace_id
        assert "Priya" not in repr(event)  # no applicant data in logs
        assert "Corolla" not in repr(event)
    assert [e["agent"] for e in events if e["event"].startswith("stage_")] == [
        "intake_agent",
        "intake_agent",
        "enrichment_agent",
        "enrichment_agent",
    ]
    assert events[-1]["decision"] is None
    assert events[-1]["total_tokens"] == 60


def test_invalid_intake_reply_fails_the_gate_and_stops_the_run(tmp_path: Path) -> None:
    client = FakeClient("not json", ENRICHMENT_REPLY)

    with capture_logs(processors=[merge_contextvars]) as events, pytest.raises(InvalidOutput):
        run_case(
            "case-001",
            APPLICATION,
            client,
            cases_dir=tmp_path / "cases",
            traces_dir=tmp_path / "traces",
        )

    assert len(client.calls) == 1  # enrichment never called
    (entry,) = read_entries(tmp_path)
    assert (entry["status"], entry["state_writes"]) == ("invalid_output", None)
    gate = [event for event in events if event["event"] == "gate_failed"]
    assert len(gate) == 1
    assert gate[0]["agent"] == "intake_agent"
    assert "not json" not in repr(gate[0])
    saved = read_case(tmp_path)
    assert saved.intake is None
    assert saved.enrichment is None


def test_print_trace_shows_both_steps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(tmp_path, FakeClient(INTAKE_REPLY, ENRICHMENT_REPLY, input_tokens=100, output_tokens=40))

    print_trace(tmp_path / "traces" / "case-001.jsonl")

    out = capsys.readouterr().out
    assert "intake / intake_agent (attempt 1)" in out
    assert "enrichment / enrichment_agent (attempt 1)" in out
    assert out.count("status=ok") == 2
    assert out.count("tokens in/out/total=100/40/140") == 2
