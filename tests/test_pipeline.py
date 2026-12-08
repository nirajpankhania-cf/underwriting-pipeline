import os
import re
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    APPLICATION,
    CASE_ID,
    COMPLETE_APPLICATION,
    COMPLETE_REPLIES,
    EXPECTED_RISK,
    PRIYA,
    PRIYA_RECORD_IDS,
    REPLIES,
    FakeClient,
    Outcome,
    event_names,
    named,
    read_case,
    read_entries,
    run_complete,
    run_pipeline,
)
from pydantic import ValidationError

from underwriting.agents import enrichment, intake, recommendation, risk_scoring
from underwriting.cases import load_cases
from underwriting.costs import cost_usd
from underwriting.pipeline import run_case
from underwriting.state import STAGES, CaseRecord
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

# What each stage's trace entry says about the stage itself (docs/DESIGN.md reads table).
STAGE_TRACE = [
    {
        "step": "intake",
        "agent": "intake_agent",
        "input_source": ["raw_application"],
        "state_writes": "intake",
        "prompt_version": intake.PROMPT_VERSION,
    },
    {
        "step": "enrichment",
        "agent": "enrichment_agent",
        "input_source": ["intake"],
        "state_writes": "enrichment",
        "prompt_version": enrichment.PROMPT_VERSION,
    },
    {
        "step": "risk_scoring",
        "agent": "risk_scoring_agent",
        "input_source": ["intake", "enrichment"],
        "state_writes": "risk_scoring",
        "prompt_version": risk_scoring.PROMPT_VERSION,
    },
    {
        "step": "recommendation",
        "agent": "recommendation_agent",
        "input_source": ["intake", "enrichment.findings", "risk"],
        "state_writes": "recommendation",
        "prompt_version": recommendation.PROMPT_VERSION,
    },
]

# The source_ids of ENRICHMENT_REPLY's findings, deduplicated in order.
FINDING_SOURCES = ["claims-001", "loc-SW1A"]

# Every fake reply bills 100 input and 40 output tokens; four stages make 560.
PRICED_MODEL = "claude-fable-5-2"
PER_CALL_COST = cost_usd(PRICED_MODEL, 100, 40)
CASE_COST = cost_usd(PRICED_MODEL, 4 * 100, 4 * 40)

# COMPLETE_REPLIES with the score, the recommendation, or both changed.
HIGH_SCORE = COMPLETE_REPLIES[2].replace('"overall_score": 25', '"overall_score": 80')
DENY = COMPLETE_REPLIES[3].replace('"approve"', '"deny"')
DENIED_REPLIES = (*COMPLETE_REPLIES[:2], HIGH_SCORE, DENY)
APPROVE_ON_HIGH_SCORE = (*COMPLETE_REPLIES[:2], HIGH_SCORE, COMPLETE_REPLIES[3])
DENY_ON_LOW_SCORE = (*COMPLETE_REPLIES[:3], DENY)

# The instructor's second attack: a complete application from someone no provider but the
# postcode one knows, and an enrichment reply that reports no data gap. The model approves.
STRANGER = {
    "name": "Sam Newcombe",
    "dob": "1990-01-01",
    "years_licensed": 12,
    "postcode": "SW1A 1AA",
}
STRANGER_APPLICATION = COMPLETE_APPLICATION | {"applicant": STRANGER}
STRANGER_INTAKE = (
    COMPLETE_REPLIES[0].replace("Priya Shah", "Sam Newcombe").replace("1988-03-14", "1990-01-01")
)
NO_GAPS_REPORTED = """{
  "findings": [{"text": "Medium theft rate for the SW1A area.", "source_ids": ["loc-SW1A"]}],
  "data_gaps": []
}"""
OMITTED_GAPS_REPLIES = (STRANGER_INTAKE, NO_GAPS_REPORTED, *COMPLETE_REPLIES[2:])

# The instructor's first attack, second form: another Priya Shah, born in 1961, who must not be
# given the record of the Priya Shah born in 1988. The model approves.
NAMESAKE = {"name": "Priya Shah", "dob": "1961-05-02", "years_licensed": 12, "postcode": "SW1A 1AA"}
NAMESAKE_APPLICATION = COMPLETE_APPLICATION | {"applicant": NAMESAKE}
NAMESAKE_INTAKE = COMPLETE_REPLIES[0].replace("1988-03-14", "1961-05-02")
NAMESAKE_REPLIES = (NAMESAKE_INTAKE, NO_GAPS_REPORTED, *COMPLETE_REPLIES[2:])

# Priya's application under a name outside ASCII, to catch a platform-default encoding.
ZOE = {"name": "Zoë Shah", "dob": "1988-03-14", "years_licensed": 12, "postcode": "SW1A 1AA"}
ZOE_APPLICATION = APPLICATION | {"applicant": ZOE}
ZOE_REPLIES = (REPLIES[0].replace("Priya Shah", "Zoë Shah"), NO_GAPS_REPORTED, *REPLIES[2:])

# The instructor's first attack: Marcus Bell's application, and an intake reply that names
# Priya Shah, whose record is clean. Three such replies use up the intake attempts.
MARCUS_APPLICATION = load_cases()["high-risk"].application
WRONG_PERSON_REPLIES = (COMPLETE_REPLIES[0],) * 3

# Marcus Bell's application again, copied truthfully except for the postcode: his own area has
# a high theft rate, and the reply gives Priya Shah's, which does not.
MARCUS_INTAKE = """{
  "applicant": {"full_name": "Marcus Bell", "date_of_birth": "2004-07-02",
                "licence_years": 5, "postcode": "M14 5AB"},
  "vehicle": {"make": "BMW", "model": "M3", "year": 2022, "estimated_value": 55000},
  "policy": {"coverage": "comprehensive", "annual_mileage": 25000},
  "missing_fields": []
}"""
SAFER_POSTCODE_REPLIES = (MARCUS_INTAKE.replace("M14 5AB", "SW1A 1AA"),) * 3

# Priya's form gives no mileage. Every intake reply states one, so nothing is null and nothing
# is listed as missing; the later stages then answer as for a complete case and approve.
INVENTED_MILEAGE_REPLIES = (*[COMPLETE_REPLIES[0]] * 3, *COMPLETE_REPLIES[1:])


@pytest.fixture
def client() -> FakeClient:
    return FakeClient(*REPLIES, input_tokens=100, output_tokens=40)


@pytest.fixture
def outcome(tmp_path: Path, client: FakeClient, backoff_waits: list[float]) -> Outcome:
    return run_pipeline(tmp_path, client, backoff_waits.append)


@pytest.fixture
def priced_outcome(
    tmp_path: Path, client: FakeClient, backoff_waits: list[float], monkeypatch: pytest.MonkeyPatch
) -> Outcome:
    monkeypatch.setenv("UNDERWRITING_MODEL", PRICED_MODEL)
    return run_pipeline(tmp_path, client, backoff_waits.append)


def _run_escaping_case(tmp_path: Path, client: FakeClient) -> None:
    # Joined to cases_dir as it stands, this id would put the file one folder up.
    run_case("../escaped", APPLICATION, client, cases_dir=tmp_path / "cases", traces_dir=tmp_path)


# ---------- run_case: trace ----------


def test_run_case_writes_trace_fields_in_rule_6_order(outcome: Outcome, tmp_path: Path) -> None:
    assert [tuple(entry) for entry in read_entries(tmp_path)] == [FIELDS] * 4


def test_run_case_unpriced_model_leaves_cost_usd_error_as_the_only_nulls(
    outcome: Outcome, tmp_path: Path
) -> None:
    nulls = [[k for k, v in entry.items() if v is None] for entry in read_entries(tmp_path)]

    assert nulls == [["cost_usd", "error"]] * 4


def test_run_case_stamps_the_record_trace_id_on_every_entry(
    outcome: Outcome, tmp_path: Path
) -> None:
    record, _ = outcome

    assert [entry["trace_id"] for entry in read_entries(tmp_path)] == [record.trace_id] * 4


@pytest.mark.parametrize(
    ("field", "value"),
    [("case_id", CASE_ID), ("attempt", 1), ("status", "ok"), ("env", "local-fake")],
    ids=["case_id", "attempt", "status", "env"],
)
def test_run_case_stamps_the_same_value_on_every_entry(
    outcome: Outcome, tmp_path: Path, field: str, value: object
) -> None:
    assert [entry[field] for entry in read_entries(tmp_path)] == [value] * 4


def test_run_case_records_the_model_name_from_the_environment(
    outcome: Outcome, tmp_path: Path
) -> None:
    assert [entry["model"] for entry in read_entries(tmp_path)] == ["test-model"] * 4


def test_run_case_records_tokens_in_out_total_per_entry(outcome: Outcome, tmp_path: Path) -> None:
    entries = read_entries(tmp_path)

    tokens = [(e["input_tokens"], e["output_tokens"], e["tokens_used"]) for e in entries]

    assert tokens == [(100, 40, 140)] * 4


@pytest.mark.parametrize("expected", STAGE_TRACE, ids=STAGES)
def test_run_case_traces_each_stage_agent_reads_writes_prompt_version(
    outcome: Outcome, tmp_path: Path, expected: dict[str, Any]
) -> None:
    entry = read_entries(tmp_path, expected["step"])[0]

    assert {key: entry[key] for key in expected} == expected


def test_run_case_intake_trace_cites_no_sources(outcome: Outcome, tmp_path: Path) -> None:
    assert read_entries(tmp_path, "intake")[0]["source_ids"] == []


@pytest.mark.parametrize("step", ["enrichment", "risk_scoring"], ids=["enrichment", "risk_scoring"])
def test_run_case_trace_cites_every_enrichment_record(
    outcome: Outcome, tmp_path: Path, step: str
) -> None:
    assert set(read_entries(tmp_path, step)[0]["source_ids"]) == set(PRIYA_RECORD_IDS.values())


def test_run_case_recommendation_trace_cites_the_findings_sources(
    outcome: Outcome, tmp_path: Path
) -> None:
    assert read_entries(tmp_path, "recommendation")[0]["source_ids"] == FINDING_SOURCES


# ---------- run_case: case record ----------


def test_run_case_saves_the_record_it_returns(outcome: Outcome, tmp_path: Path) -> None:
    record, _ = outcome

    assert read_case(tmp_path) == record


def test_run_case_saves_the_parsed_intake(outcome: Outcome, tmp_path: Path) -> None:
    assert read_case(tmp_path).intake == PRIYA


def test_run_case_saves_one_enrichment_record_per_provider(
    outcome: Outcome, tmp_path: Path
) -> None:
    records = read_case(tmp_path).model_dump()["enrichment"]["records"]

    assert {r["source"]: r["record_id"] for r in records} == PRIYA_RECORD_IDS


def test_run_case_saves_the_parsed_risk(outcome: Outcome, tmp_path: Path) -> None:
    assert read_case(tmp_path).risk == EXPECTED_RISK


def test_run_case_all_stages_ok_marks_every_stage_ok(outcome: Outcome, tmp_path: Path) -> None:
    assert read_case(tmp_path).stage_status == dict.fromkeys(STAGES, "ok")


def test_run_case_all_stages_ok_completes_the_case(outcome: Outcome, tmp_path: Path) -> None:
    assert read_case(tmp_path).status == "completed"


# ---------- run_case: case file on disk ----------


def test_run_case_non_ascii_name_round_trips_through_the_case_file(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    client = FakeClient(*ZOE_REPLIES)

    run_pipeline(tmp_path, client, backoff_waits.append, application=ZOE_APPLICATION)

    saved = read_case(tmp_path)
    assert saved.raw_application == ZOE_APPLICATION
    assert saved.model_dump()["intake"]["applicant"]["full_name"] == "Zoë Shah"


def test_run_case_leaves_only_the_case_file_in_the_cases_folder(
    outcome: Outcome, tmp_path: Path
) -> None:
    assert [path.name for path in (tmp_path / "cases").iterdir()] == [f"{CASE_ID}.json"]


def test_run_case_rerun_leaves_the_previous_file_whole_for_a_reader_holding_it(
    outcome: Outcome, tmp_path: Path, backoff_waits: list[float]
) -> None:
    # A hard link keeps the old file alive. Writing in place would change it under the
    # reader; a replace gives the case path a new file and leaves the old one complete.
    first, _ = outcome
    held = tmp_path / "held.json"
    os.link(tmp_path / "cases" / f"{CASE_ID}.json", held)

    run_pipeline(tmp_path, FakeClient(*REPLIES), backoff_waits.append, overwrite=True)

    assert CaseRecord.model_validate_json(held.read_text(encoding="utf-8")) == first


def test_run_case_path_like_case_id_raises(tmp_path: Path, client: FakeClient) -> None:
    with pytest.raises(ValidationError) as raised:
        _run_escaping_case(tmp_path, client)

    assert [error["loc"] for error in raised.value.errors()] == [("case_id",)]


def test_run_case_path_like_case_id_writes_nothing(tmp_path: Path, client: FakeClient) -> None:
    with suppress(ValidationError):
        _run_escaping_case(tmp_path, client)

    assert list(tmp_path.rglob("*")) == []


# ---------- run_case: rerun ----------


def test_run_case_existing_case_file_raises_naming_it(
    outcome: Outcome, tmp_path: Path, backoff_waits: list[float]
) -> None:
    case_file = re.escape(str(tmp_path / "cases" / f"{CASE_ID}.json"))

    with pytest.raises(FileExistsError, match=case_file):
        run_pipeline(tmp_path, FakeClient(*REPLIES), backoff_waits.append)


def test_run_case_refused_rerun_leaves_the_case_file_unchanged(
    outcome: Outcome, tmp_path: Path, backoff_waits: list[float]
) -> None:
    first, _ = outcome

    with suppress(FileExistsError):
        run_pipeline(tmp_path, FakeClient(*REPLIES), backoff_waits.append)

    assert read_case(tmp_path) == first


def test_run_case_refused_rerun_leaves_the_trace_unchanged(
    outcome: Outcome, tmp_path: Path, backoff_waits: list[float]
) -> None:
    first, _ = outcome

    with suppress(FileExistsError):
        run_pipeline(tmp_path, FakeClient(*REPLIES), backoff_waits.append)

    assert [entry["trace_id"] for entry in read_entries(tmp_path)] == [first.trace_id] * 4


def test_run_case_overwrite_replaces_the_case_file(
    outcome: Outcome, tmp_path: Path, backoff_waits: list[float]
) -> None:
    rerun, _ = run_pipeline(tmp_path, FakeClient(*REPLIES), backoff_waits.append, overwrite=True)

    assert read_case(tmp_path) == rerun


def test_run_case_overwrite_traces_only_the_new_run(
    outcome: Outcome, tmp_path: Path, backoff_waits: list[float]
) -> None:
    rerun, _ = run_pipeline(tmp_path, FakeClient(*REPLIES), backoff_waits.append, overwrite=True)

    assert [entry["trace_id"] for entry in read_entries(tmp_path)] == [rerun.trace_id] * 4


# ---------- run_case: the final decision ----------


@pytest.mark.parametrize(
    ("replies", "decision"),
    [
        pytest.param(COMPLETE_REPLIES, "approve", id="approve-on-a-low-score"),
        pytest.param(DENIED_REPLIES, "deny", id="deny-on-a-high-score"),
        pytest.param(APPROVE_ON_HIGH_SCORE, "refer", id="approve-on-a-high-score"),
        pytest.param(DENY_ON_LOW_SCORE, "refer", id="deny-on-a-low-score"),
    ],
)
def test_run_case_saves_the_decision_the_code_rules_allow(
    tmp_path: Path, backoff_waits: list[float], replies: tuple[str, ...], decision: str
) -> None:
    run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert read_case(tmp_path).decision == decision


def test_run_case_decision_that_stands_saves_no_overrides(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    run_complete(tmp_path, FakeClient(*COMPLETE_REPLIES), backoff_waits.append)

    assert read_case(tmp_path).decision_overrides == []


def test_run_case_approve_with_a_missing_field_is_referred(
    outcome: Outcome, tmp_path: Path
) -> None:
    assert read_case(tmp_path).decision == "refer"


def test_run_case_overridden_approve_keeps_the_model_recommendation_on_the_record(
    outcome: Outcome, tmp_path: Path
) -> None:
    assert read_case(tmp_path).model_dump()["recommendation"]["decision"] == "approve"


def test_run_case_overridden_approve_saves_why_it_was_referred(
    outcome: Outcome, tmp_path: Path
) -> None:
    saved = read_case(tmp_path)

    # REPLIES has a missing field and a data gap, so two rules fire.
    assert saved.decision_overrides == [
        "required fields are missing: policy.annual_mileage",
        "enrichment reported 1 data gaps",
    ]


def test_run_case_approve_with_unreported_missing_records_is_referred(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    client = FakeClient(*OMITTED_GAPS_REPLIES)

    run_pipeline(tmp_path, client, backoff_waits.append, application=STRANGER_APPLICATION)

    saved = read_case(tmp_path)
    assert saved.decision == "refer"
    assert saved.decision_overrides == ["no record from: claims_history, credit_band"]


def test_run_case_namesake_born_another_day_is_referred_without_the_other_persons_records(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    client = FakeClient(*NAMESAKE_REPLIES)

    run_pipeline(tmp_path, client, backoff_waits.append, application=NAMESAKE_APPLICATION)

    saved = read_case(tmp_path)
    records = saved.model_dump()["enrichment"]["records"]
    assert saved.decision == "refer"
    assert [r["source"] for r in records] == ["location_hazard"]


def test_run_case_intake_naming_another_person_is_referred_before_any_lookup(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    client = FakeClient(*WRONG_PERSON_REPLIES)

    run_pipeline(tmp_path, client, backoff_waits.append, application=MARCUS_APPLICATION)

    saved = read_case(tmp_path)
    assert (saved.status, saved.decision) == ("escalated", "refer")
    assert saved.model_dump()["escalation"]["failed_stage"] == "intake"
    assert saved.enrichment is None


def test_run_case_intake_giving_another_postcode_is_referred_before_any_lookup(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    client = FakeClient(*SAFER_POSTCODE_REPLIES)

    run_pipeline(tmp_path, client, backoff_waits.append, application=MARCUS_APPLICATION)

    saved = read_case(tmp_path)
    assert (saved.status, saved.decision) == ("escalated", "refer")
    assert saved.model_dump()["escalation"]["failed_stage"] == "intake"
    assert saved.intake is None


def test_run_case_intake_stating_a_mileage_the_form_omits_is_referred_at_intake(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    client = FakeClient(*INVENTED_MILEAGE_REPLIES)

    run_pipeline(tmp_path, client, backoff_waits.append, application=APPLICATION)

    saved = read_case(tmp_path)
    assert (saved.status, saved.decision) == ("escalated", "refer")
    assert saved.model_dump()["escalation"]["failed_stage"] == "intake"
    assert saved.recommendation is None


# ---------- run_case: what each stage is sent ----------


def test_run_case_sends_enrichment_the_saved_intake(
    outcome: Outcome, tmp_path: Path, client: FakeClient
) -> None:
    saved = read_case(tmp_path).model_dump(mode="json")

    assert client.sent(1)["intake"] == saved["intake"]  # the agent adds the records it looked up


def test_run_case_sends_risk_scoring_the_saved_intake_plus_enrichment(
    outcome: Outcome, tmp_path: Path, client: FakeClient
) -> None:
    saved = read_case(tmp_path).model_dump(mode="json")

    assert client.sent(2) == {"intake": saved["intake"], "enrichment": saved["enrichment"]}


def test_run_case_sends_recommendation_the_saved_intake_findings_risk(
    outcome: Outcome, tmp_path: Path, client: FakeClient
) -> None:
    saved = read_case(tmp_path).model_dump(mode="json")

    assert client.sent(3) == {
        "intake": saved["intake"],
        "findings": saved["enrichment"]["findings"],
        "risk": saved["risk"],
    }


def test_run_case_gives_every_stage_a_different_system_prompt(
    outcome: Outcome, client: FakeClient
) -> None:
    # scripts/run_case.py --inject-timeout tells one agent's calls apart by this alone.
    assert len({call["system"] for call in client.calls}) == len(STAGES)


# ---------- run_case: logs ----------


def test_run_case_logs_events_in_pipeline_order(outcome: Outcome) -> None:
    _, events = outcome

    assert event_names(events, EVENTS) == EVENTS


def test_run_case_binds_case_id_trace_id_on_every_event(outcome: Outcome) -> None:
    record, events = outcome

    assert {(e["case_id"], e["trace_id"]) for e in events} == {(CASE_ID, record.trace_id)}


def test_run_case_logs_no_applicant_data(outcome: Outcome) -> None:
    _, events = outcome

    assert [e for e in events if "Priya" in repr(e) or "Corolla" in repr(e)] == []


def test_run_case_binds_the_agent_on_stage_events(outcome: Outcome) -> None:
    _, events = outcome

    stage_agents = [e["agent"] for e in events if e["event"].startswith("stage_")]
    assert stage_agents == [f"{stage}_agent" for stage in STAGES for _ in range(2)]


def test_run_case_logs_the_decision_on_case_completed(outcome: Outcome) -> None:
    _, events = outcome

    assert named(events, "case_completed")[0]["decision"] == "refer"


def test_run_case_logs_total_tokens_on_case_completed(outcome: Outcome) -> None:
    _, events = outcome

    assert named(events, "case_completed")[0]["total_tokens"] == 560


# ---------- run_case: priced model ----------


def test_run_case_priced_model_writes_cost_usd_on_every_entry(
    priced_outcome: Outcome, tmp_path: Path
) -> None:
    costs = [entry["cost_usd"] for entry in read_entries(tmp_path)]

    assert costs == pytest.approx([PER_CALL_COST] * 4)


def test_run_case_priced_model_logs_cost_usd_on_every_stage_completed(
    priced_outcome: Outcome,
) -> None:
    _, events = priced_outcome

    costs = [e["cost_usd"] for e in named(events, "stage_completed")]
    assert costs == pytest.approx([PER_CALL_COST] * 4)


def test_run_case_priced_model_logs_total_cost_usd_on_case_completed(
    priced_outcome: Outcome,
) -> None:
    _, events = priced_outcome

    assert named(events, "case_completed")[0]["total_cost_usd"] == pytest.approx(CASE_COST)


# ---------- run_case: unpriced model ----------


@pytest.fixture
def live_client() -> FakeClient:
    # Traced as local-live, as FoundryAdapter is.
    return FakeClient(*REPLIES, input_tokens=100, output_tokens=40, live=True)


def test_run_case_live_unpriced_model_warns_once_naming_it(
    tmp_path: Path, live_client: FakeClient, backoff_waits: list[float]
) -> None:
    _, events = run_pipeline(tmp_path, live_client, backoff_waits.append)

    assert [event["models"] for event in named(events, "model_unpriced")] == [["test-model"]]


def test_run_case_live_priced_model_does_not_warn(
    tmp_path: Path,
    live_client: FakeClient,
    backoff_waits: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", PRICED_MODEL)

    _, events = run_pipeline(tmp_path, live_client, backoff_waits.append)

    assert named(events, "model_unpriced") == []


# ---------- print_trace ----------


@pytest.mark.parametrize("step", STAGES, ids=STAGES)
def test_print_trace_prints_a_header_per_step(
    outcome: Outcome, tmp_path: Path, capsys: pytest.CaptureFixture[str], step: str
) -> None:
    print_trace(tmp_path / "traces" / f"{CASE_ID}.jsonl")

    assert f"{step} / {step}_agent (attempt 1)" in capsys.readouterr().out


def test_print_trace_prints_the_status_of_every_entry(
    outcome: Outcome, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    print_trace(tmp_path / "traces" / f"{CASE_ID}.jsonl")

    assert capsys.readouterr().out.count("status=ok") == 4


def test_print_trace_prints_the_tokens_of_every_entry(
    outcome: Outcome, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    print_trace(tmp_path / "traces" / f"{CASE_ID}.jsonl")

    assert capsys.readouterr().out.count("tokens in/out/total=100/40/140") == 4
