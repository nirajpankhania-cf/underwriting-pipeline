"""run_case hands each stage's output to the next through the case record and traces every call."""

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
from test_recommendation import CANNED_REPLY as RECOMMENDATION_REPLY
from test_risk_scoring import CANNED_REPLY as RISK_REPLY
from test_risk_scoring import EXPECTED as EXPECTED_RISK

from underwriting.llm import AgentFailure
from underwriting.pipeline import _checked, run_case
from underwriting.state import CaseRecord, RiskOutput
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
    "stage_started",
    "stage_completed",
    "stage_started",
    "stage_completed",
    "case_completed",
]

# One canned reply per stage, in pipeline order. The intake reply reports policy.annual_mileage
# as missing, so the recommendation agent's own guardrail turns the canned "approve" into "refer".
REPLIES = (INTAKE_REPLY, ENRICHMENT_REPLY, RISK_REPLY, RECOMMENDATION_REPLY)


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


def test_four_stages_write_four_complete_trace_entries(tmp_path: Path) -> None:
    client = FakeClient(*REPLIES, input_tokens=100, output_tokens=40)

    record, _ = run(tmp_path, client)

    intake, enrichment, risk, recommendation = read_entries(tmp_path)
    for entry in (intake, enrichment, risk, recommendation):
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
    assert (risk["step"], risk["agent"]) == ("risk_scoring", "risk_scoring_agent")
    assert risk["input_source"] == ["intake", "enrichment"]
    assert risk["state_writes"] == "risk_scoring"
    assert risk["prompt_version"] == "risk-scoring-v1"
    assert set(risk["source_ids"]) == set(PRIYA_RECORD_IDS.values())
    assert (recommendation["step"], recommendation["agent"]) == (
        "recommendation",
        "recommendation_agent",
    )
    assert recommendation["input_source"] == ["intake", "enrichment.findings", "risk"]
    assert recommendation["state_writes"] == "recommendation"
    assert recommendation["prompt_version"] == "recommendation-v1"
    assert record.enrichment is not None
    cited = [rid for finding in record.enrichment.findings for rid in finding.source_ids]
    assert recommendation["source_ids"] == list(dict.fromkeys(cited))


def test_enrichment_reads_intake_from_the_saved_case_record(tmp_path: Path) -> None:
    client = FakeClient(*REPLIES)

    record, _ = run(tmp_path, client)

    saved = read_case(tmp_path)
    assert saved == record
    assert saved.intake == EXPECTED
    assert saved.enrichment is not None
    assert {r.source: r.record_id for r in saved.enrichment.records} == PRIYA_RECORD_IDS
    assert saved.stage_status == {
        "intake": "ok",
        "enrichment": "ok",
        "risk_scoring": "ok",
        "recommendation": "ok",
    }
    assert saved.status == "completed"
    assert saved.risk == EXPECTED_RISK
    assert saved.recommendation is not None
    # EXPECTED.missing_fields is non-empty, so the agent's guardrail refers the canned approve.
    assert saved.recommendation.decision == "refer"
    assert saved.decision == saved.recommendation.decision
    sent_to_enrichment = json.loads(client.calls[1]["messages"][0]["content"])
    assert sent_to_enrichment["intake"] == EXPECTED.model_dump(mode="json")


def test_risk_scoring_reads_intake_and_enrichment_from_the_saved_case_record(
    tmp_path: Path,
) -> None:
    client = FakeClient(*REPLIES)

    run(tmp_path, client)

    saved = read_case(tmp_path)
    assert saved.intake is not None and saved.enrichment is not None
    sent_to_risk = json.loads(client.calls[2]["messages"][0]["content"])
    assert set(sent_to_risk) == {"intake", "enrichment"}
    assert sent_to_risk["intake"] == saved.intake.model_dump(mode="json")
    assert sent_to_risk["enrichment"] == saved.enrichment.model_dump(mode="json")


def test_recommendation_reads_intake_findings_and_risk_from_the_saved_case_record(
    tmp_path: Path,
) -> None:
    client = FakeClient(*REPLIES)

    run(tmp_path, client)

    saved = read_case(tmp_path)
    assert saved.intake is not None and saved.enrichment is not None and saved.risk is not None
    sent = json.loads(client.calls[3]["messages"][0]["content"])
    assert set(sent) == {"intake", "findings", "risk"}
    assert sent["intake"] == saved.intake.model_dump(mode="json")
    assert sent["findings"] == [f.model_dump(mode="json") for f in saved.enrichment.findings]
    assert sent["risk"] == saved.risk.model_dump(mode="json")


def test_log_events_run_in_order_and_carry_the_case_ids(tmp_path: Path) -> None:
    record, events = run(tmp_path, FakeClient(*REPLIES))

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
        "risk_scoring_agent",
        "risk_scoring_agent",
        "recommendation_agent",
        "recommendation_agent",
    ]
    assert events[-1]["decision"] == "refer"  # the agent's missing-fields guardrail
    assert events[-1]["total_tokens"] == 120


def test_range_check_rejects_a_risk_score_outside_0_to_100() -> None:
    # model_construct skips validation: the only way to build an out-of-range RiskOutput.
    unchecked = RiskOutput.model_construct(factors=[], overall_score=150, rationale="unchecked")

    with pytest.raises(ValueError, match="150"):
        _checked(unchecked)
    assert _checked(EXPECTED_RISK) is EXPECTED_RISK


def test_invalid_intake_reply_fails_the_gate_and_stops_the_run(tmp_path: Path) -> None:
    client = FakeClient("not json", "not json", "not json")

    with capture_logs(processors=[merge_contextvars]) as events, pytest.raises(AgentFailure):
        run_case(
            "case-001",
            APPLICATION,
            client,
            cases_dir=tmp_path / "cases",
            traces_dir=tmp_path / "traces",
        )

    assert len(client.calls) == 3  # enrichment never called
    entries = read_entries(tmp_path)
    assert [(e["status"], e["state_writes"]) for e in entries] == [("invalid_output", None)] * 3
    gate = [event for event in events if event["event"] == "gate_failed"]
    assert len(gate) == 3
    assert gate[0]["agent"] == "intake_agent"
    assert "not json" not in repr(gate[0])
    saved = read_case(tmp_path)
    assert saved.intake is None
    assert saved.enrichment is None


def test_invalid_recommendation_reply_fails_the_gate_after_risk_is_written(
    tmp_path: Path,
) -> None:
    client = FakeClient(
        INTAKE_REPLY, ENRICHMENT_REPLY, RISK_REPLY, "not json", "not json", "not json"
    )

    with pytest.raises(AgentFailure):
        run_case(
            "case-001",
            APPLICATION,
            client,
            cases_dir=tmp_path / "cases",
            traces_dir=tmp_path / "traces",
        )

    assert len(client.calls) == 6
    entries = read_entries(tmp_path)
    assert len(entries) == 6
    assert (entries[5]["status"], entries[5]["state_writes"]) == ("invalid_output", None)
    saved = read_case(tmp_path)
    assert saved.risk == EXPECTED_RISK
    assert saved.recommendation is None
    assert saved.decision is None
    assert saved.status == "in_progress"
    assert saved.stage_status["recommendation"] == "pending"


def test_print_trace_shows_all_four_steps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path, FakeClient(*REPLIES, input_tokens=100, output_tokens=40))

    print_trace(tmp_path / "traces" / "case-001.jsonl")

    out = capsys.readouterr().out
    assert "intake / intake_agent (attempt 1)" in out
    assert "enrichment / enrichment_agent (attempt 1)" in out
    assert "risk_scoring / risk_scoring_agent (attempt 1)" in out
    assert "recommendation / recommendation_agent (attempt 1)" in out
    assert out.count("status=ok") == 4
    assert out.count("tokens in/out/total=100/40/140") == 4


def test_priced_model_fills_cost_usd_on_every_entry_and_the_case_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "claude-fable-5-2")  # $8 / $40 per million tokens
    per_call = 100 * 8 / 1e6 + 40 * 40 / 1e6

    _, events = run(tmp_path, FakeClient(*REPLIES, input_tokens=100, output_tokens=40))

    assert [entry["cost_usd"] for entry in read_entries(tmp_path)] == pytest.approx([per_call] * 4)
    completed = [e for e in events if e["event"] == "stage_completed"]
    assert [e["cost_usd"] for e in completed] == pytest.approx([per_call] * 4)
    assert events[-1]["total_cost_usd"] == pytest.approx(4 * per_call)
