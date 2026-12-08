from pathlib import Path
from typing import Any

import pytest
from conftest import (
    CASE_ID,
    COMPLETE_PRIYA,
    COMPLETE_REPLIES,
    EXPECTED_RISK,
    INTAKE_REPLY,
    RISK_FAILED,
    RISK_REPLY,
    RISK_RETRIED,
    FakeClient,
    Replies,
    connection_error,
    event_names,
    named,
    read_case,
    read_entries,
    rejected,
    run_complete,
    timeout,
)
from structlog.typing import EventDict

from underwriting.agents import recommendation
from underwriting.llm import Completion
from underwriting.state import STAGES, CaseRecord, Escalation, Stage

# Scripted replies, one per model call. A timeout is one failed attempt. The case is complete,
# so it is approved when every stage answers and a refer below can only come from the failure.
OK_TO_RISK: Replies = COMPLETE_REPLIES[:2]
INTAKE_FAILED: Replies = ("not json", "not json", "not json")
RECOMMENDATION_FAILED: Replies = (*OK_TO_RISK, RISK_REPLY, timeout(), timeout(), timeout())

# An intake reply that puts the applicant's first name where a number belongs. The gate rejects
# it three times; its error may name the field but must not quote the value.
NAME_AS_LICENCE_YEARS = INTAKE_REPLY.replace('"licence_years": 12', '"licence_years": "Priya"')
INTAKE_SCHEMA_INVALID: Replies = (NAME_AS_LICENCE_YEARS,) * 3

SECTIONS = ("intake", "enrichment", "risk", "recommendation")

TIMEOUT_ERROR = f"ModelTimeout: {timeout()}"
REJECTED_ERROR = f"ModelRejected: {rejected()}"

# Every event that marks a case or stage boundary; other events may come and go.
CASE_AND_STAGE_EVENTS = (
    "case_started", "stage_started", "stage_completed", "case_completed", "case_escalated",
)  # fmt: skip

# Trace entries as (step, attempt, status).
OK_UNTIL_RISK = [("intake", 1, "ok"), ("enrichment", 1, "ok")]
RISK_OK = [("risk_scoring", 1, "ok")]
RECOMMENDATION_OK = [("recommendation", 1, "ok")]
RISK_TIMEOUTS = [("risk_scoring", n, "timeout") for n in (1, 2, 3)]
RECOMMENDATION_TIMEOUTS = [("recommendation", n, "timeout") for n in (1, 2, 3)]
INTAKE_INVALID = [("intake", n, "invalid_output") for n in (1, 2, 3)]

ESCALATED = [
    pytest.param(RISK_FAILED, id="risk_scoring"),
    pytest.param(INTAKE_FAILED, id="intake"),
    pytest.param(RECOMMENDATION_FAILED, id="recommendation"),
]

# Every stage failing in every way an attempt can fail: three attempts, then escalation.
FAILURES = {"timeout": timeout(), "unavailable": connection_error(), "invalid_output": "not json"}
EVERY_FAILURE = [
    pytest.param((*COMPLETE_REPLIES[:index], failure, failure, failure), id=f"{stage}-{kind}")
    for index, stage in enumerate(STAGES)
    for kind, failure in FAILURES.items()
]

# A stage before the recommendation failing three times in each way.
UPSTREAM_FAILURES = [
    pytest.param((*COMPLETE_REPLIES[:index], failure, failure, failure), id=f"{stage}-{kind}")
    for index, stage in enumerate(STAGES[:-1])
    for kind, failure in FAILURES.items()
]

# Every stage hitting an error nothing retries: a bug, a bad fixture, a full disk.
CRASH = RuntimeError("LEAKED applicant detail")
EVERY_CRASH = [
    pytest.param((*COMPLETE_REPLIES[:index], CRASH), stage, id=stage)
    for index, stage in enumerate(STAGES)
]


def _attempts(entries: list[dict[str, Any]]) -> list[tuple[str, int, str]]:
    return [(e["step"], e["attempt"], e["status"]) for e in entries]


class SavedSectionsSpy(FakeClient):
    """Before each reply, notes which sections of the saved case record are already written."""

    def __init__(self, case_file: Path, *replies: str | Exception) -> None:
        super().__init__(*replies)
        self.case_file = case_file
        self.saved: list[list[str]] = []

    def complete(self, *, system: str, user: str, max_tokens: int, timeout: float) -> Completion:
        on_disk = CaseRecord.model_validate_json(self.case_file.read_text())
        self.saved.append([s for s in SECTIONS if getattr(on_disk, s) is not None])
        return super().complete(system=system, user=user, max_tokens=max_tokens, timeout=timeout)


class RecommendationForbidden(FakeClient):
    """Fails the test the moment the recommendation agent calls the model."""

    def complete(self, *, system: str, user: str, max_tokens: int, timeout: float) -> Completion:
        if system == recommendation.SYSTEM_PROMPT:
            # pytest.fail raises past the orchestrator's catch-all for Exception, so the
            # call cannot be turned into an escalation and go unnoticed.
            pytest.fail("the recommendation agent was called after an upstream failure")
        return super().complete(system=system, user=user, max_tokens=max_tokens, timeout=timeout)


def _with_error_type_only(escalation: Escalation | None) -> Escalation | None:
    # The error's type is the contract; its message after the colon is the library's wording.
    if escalation is None:
        return None
    return escalation.model_copy(update={"error": escalation.error.partition(":")[0]})


def _stage_events(events: list[EventDict]) -> list[tuple[str, str]]:
    return [(e["event"], e["agent"]) for e in events if e["event"].startswith("stage_")]


# ---------- run_case: one timeout, then success ----------


def test_run_case_one_timeout_in_risk_scoring_completes_the_case(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*RISK_RETRIED), backoff_waits.append)

    assert (record.status, record.escalation) == ("completed", None)


def test_run_case_one_timeout_in_risk_scoring_marks_every_stage_ok(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*RISK_RETRIED), backoff_waits.append)

    assert record.stage_status == dict.fromkeys(STAGES, "ok")


def test_run_case_one_timeout_in_risk_scoring_keeps_the_retried_score(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*RISK_RETRIED), backoff_waits.append)

    assert record.risk == EXPECTED_RISK


def test_run_case_one_timeout_in_risk_scoring_still_approves_the_case(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*RISK_RETRIED), backoff_waits.append)

    assert record.decision == "approve"


def test_run_case_one_timeout_in_risk_scoring_waits_once_before_the_retry(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    run_complete(tmp_path, FakeClient(*RISK_RETRIED), backoff_waits.append)

    assert backoff_waits == [1.0]


def test_run_case_one_timeout_in_risk_scoring_traces_the_failed_attempt_without_output(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    run_complete(tmp_path, FakeClient(*RISK_RETRIED), backoff_waits.append)

    first, _ = read_entries(tmp_path, "risk_scoring")

    assert first["output"] is None
    assert first["tokens_used"] == 0
    assert first["error"] == TIMEOUT_ERROR


@pytest.mark.parametrize(
    ("replies", "state_writes"),
    [
        pytest.param(RISK_RETRIED, [(1, None), (2, "risk_scoring")], id="retried_once"),
        pytest.param(RISK_FAILED, [(1, None), (2, None), (3, None)], id="failed"),
    ],
)
def test_run_case_risk_scoring_traces_state_writes_only_on_the_ok_attempt(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, state_writes: list[Any]
) -> None:
    run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    entries = read_entries(tmp_path, "risk_scoring")

    assert [(e["attempt"], e["state_writes"]) for e in entries] == state_writes


# ---------- run_case: a stage fails three times ----------


@pytest.mark.parametrize("replies", EVERY_FAILURE)
def test_run_case_any_stage_failing_three_times_escalates_as_refer(
    tmp_path: Path, backoff_waits: list[float], replies: Replies
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert (record.status, record.decision) == ("escalated", "refer")


@pytest.mark.parametrize("replies", EVERY_FAILURE)
def test_run_case_any_stage_failing_three_times_writes_no_recommendation(
    tmp_path: Path, backoff_waits: list[float], replies: Replies
) -> None:
    run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert read_case(tmp_path).recommendation is None


@pytest.mark.parametrize(
    ("replies", "stage", "error_type"),
    [
        pytest.param(RISK_FAILED, "risk_scoring", "ModelTimeout", id="risk_scoring"),
        pytest.param(INTAKE_FAILED, "intake", "InvalidOutput", id="intake"),
        pytest.param(RECOMMENDATION_FAILED, "recommendation", "ModelTimeout", id="recommendation"),
    ],
)
def test_run_case_stage_failing_three_times_records_the_escalation(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, stage: Stage, error_type: str
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    expected = Escalation(failed_stage=stage, error=error_type, attempts=3)
    assert _with_error_type_only(record.escalation) == expected


@pytest.mark.parametrize(
    ("replies", "stage_status"),
    [
        pytest.param(RISK_FAILED, ("ok", "ok", "failed", "skipped"), id="risk_scoring"),
        pytest.param(INTAKE_FAILED, ("failed", "skipped", "skipped", "skipped"), id="intake"),
        pytest.param(RECOMMENDATION_FAILED, ("ok", "ok", "ok", "failed"), id="recommendation"),
    ],
)
def test_run_case_stage_failing_three_times_fails_it_then_skips_the_rest(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, stage_status: tuple[str, ...]
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert record.stage_status == dict(zip(STAGES, stage_status, strict=True))


@pytest.mark.parametrize(
    ("replies", "empty"),
    [
        pytest.param(RISK_FAILED, ["risk", "recommendation"], id="risk_scoring"),
        pytest.param(INTAKE_FAILED, list(SECTIONS), id="intake"),
        pytest.param(RECOMMENDATION_FAILED, ["recommendation"], id="recommendation"),
    ],
)
def test_run_case_stage_failing_three_times_leaves_its_section_onward_empty(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, empty: list[str]
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert [s for s in SECTIONS if getattr(record, s) is None] == empty


@pytest.mark.parametrize(
    ("replies", "section", "kept"),
    [
        pytest.param(RISK_FAILED, "intake", COMPLETE_PRIYA, id="risk_scoring_keeps_intake"),
        pytest.param(RECOMMENDATION_FAILED, "risk", EXPECTED_RISK, id="recommendation_keeps_risk"),
    ],
)
def test_run_case_stage_failing_three_times_keeps_sections_written_before_it(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, section: str, kept: object
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert getattr(record, section) == kept


def test_run_case_risk_scoring_failing_three_times_waits_with_backoff(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    run_complete(tmp_path, FakeClient(*RISK_FAILED), backoff_waits.append)

    assert backoff_waits == [1.0, 2.0]


@pytest.mark.parametrize("replies", UPSTREAM_FAILURES)
def test_run_case_upstream_stage_failing_three_times_never_calls_the_recommendation_agent(
    tmp_path: Path, backoff_waits: list[float], replies: Replies
) -> None:
    # allow: no assert; RecommendationForbidden fails the test if the agent is called
    run_complete(tmp_path, RecommendationForbidden(*replies), backoff_waits.append)


# ---------- run_case: a request the host rejects ----------


def test_run_case_rejected_request_escalates_after_one_attempt(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    # The second reply would answer intake if the rejection were retried.
    client = FakeClient(rejected(), *COMPLETE_REPLIES)

    record, _ = run_complete(tmp_path, client, backoff_waits.append)

    assert record.escalation == Escalation(failed_stage="intake", error=REJECTED_ERROR, attempts=1)


# ---------- run_case: an error nothing retries ----------


@pytest.mark.parametrize(("replies", "stage"), EVERY_CRASH)
def test_run_case_unexpected_error_in_any_stage_escalates_as_refer(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, stage: Stage
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert (record.status, record.decision) == ("escalated", "refer")


@pytest.mark.parametrize(("replies", "stage"), EVERY_CRASH)
def test_run_case_unexpected_error_saves_an_escalation_naming_the_stage(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, stage: Stage
) -> None:
    run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    expected = Escalation(failed_stage=stage, error="unexpected RuntimeError", attempts=1)
    assert read_case(tmp_path).escalation == expected


def test_run_case_unexpected_error_is_not_retried(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    run_complete(tmp_path, FakeClient(CRASH), backoff_waits.append)

    assert backoff_waits == []


def test_run_case_unexpected_error_logs_stage_crashed_with_the_error_type(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(CRASH), backoff_waits.append)

    (event,) = named(events, "stage_crashed")

    assert (event["log_level"], event["error"]) == ("error", "RuntimeError")


def test_run_case_unexpected_error_message_reaches_neither_logs_nor_record(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    # The message of an unexpected error can quote applicant data; CRASH stands in for one.
    record, events = run_complete(tmp_path, FakeClient(CRASH), backoff_waits.append)

    assert "LEAKED" not in repr(events) + record.model_dump_json()


def test_run_case_unwritable_trace_folder_escalates_as_refer(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    (tmp_path / "traces").write_text("a file where the trace folder should be")

    record, _ = run_complete(tmp_path, FakeClient(*COMPLETE_REPLIES), backoff_waits.append)

    assert (record.status, record.decision) == ("escalated", "refer")


def test_run_case_model_name_missing_escalates_before_any_attempt(
    tmp_path: Path, backoff_waits: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNDERWRITING_MODEL")

    record, _ = run_complete(tmp_path, FakeClient(*COMPLETE_REPLIES), backoff_waits.append)

    expected = Escalation(failed_stage="intake", error="unexpected KeyError", attempts=0)
    assert record.escalation == expected


# ---------- run_case: the record is saved after every stage ----------


def test_run_case_saves_each_section_before_the_next_stage_starts(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    spy = SavedSectionsSpy(tmp_path / "cases" / f"{CASE_ID}.json", *COMPLETE_REPLIES)

    run_complete(tmp_path, spy, backoff_waits.append)

    assert spy.saved == [list(SECTIONS[:stage]) for stage in range(4)]


# ---------- run_case: the saved record and the trace ----------


@pytest.mark.parametrize(
    "replies",
    [
        pytest.param(RISK_RETRIED, id="risk_scoring_retried_once"),
        pytest.param(RISK_FAILED, id="risk_scoring_failed"),
        pytest.param(INTAKE_FAILED, id="intake_failed"),
        pytest.param(RECOMMENDATION_FAILED, id="recommendation_failed"),
    ],
)
def test_run_case_retried_or_failed_case_saves_the_record_it_returns(
    tmp_path: Path, backoff_waits: list[float], replies: Replies
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert read_case(tmp_path) == record


@pytest.mark.parametrize(
    ("replies", "attempts"),
    [
        pytest.param(
            RISK_RETRIED,
            OK_UNTIL_RISK + RISK_TIMEOUTS[:1] + [("risk_scoring", 2, "ok")] + RECOMMENDATION_OK,
            id="risk_scoring_retried_once",
        ),
        pytest.param(RISK_FAILED, OK_UNTIL_RISK + RISK_TIMEOUTS, id="risk_scoring_failed"),
        pytest.param(INTAKE_FAILED, INTAKE_INVALID, id="intake_failed"),
        pytest.param(
            RECOMMENDATION_FAILED,
            OK_UNTIL_RISK + RISK_OK + RECOMMENDATION_TIMEOUTS,
            id="recommendation_failed",
        ),
    ],
)
def test_run_case_traces_every_attempt_with_its_status(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, attempts: list[Any]
) -> None:
    run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    assert _attempts(read_entries(tmp_path)) == attempts


# ---------- run_case: logs ----------


def test_run_case_one_timeout_in_risk_scoring_logs_one_retry(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*RISK_RETRIED), backoff_waits.append)

    (retry,) = named(events, "llm_retry")

    expected = {"agent": "risk_scoring_agent", "attempt": 1, "wait_s": 1.0, "error": "ModelTimeout"}
    assert {key: retry[key] for key in expected} == expected


def test_run_case_risk_scoring_failing_three_times_logs_a_retry_per_wait(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*RISK_FAILED), backoff_waits.append)

    retries = named(events, "llm_retry")

    assert [(e["agent"], e["attempt"], e["wait_s"]) for e in retries] == [
        ("risk_scoring_agent", 1, 1.0),
        ("risk_scoring_agent", 2, 2.0),
    ]


@pytest.mark.parametrize(
    ("replies", "case_events"),
    [
        pytest.param(RISK_RETRIED, ["case_started", "case_completed"], id="retried_once_completes"),
        pytest.param(RISK_FAILED, ["case_started", "case_escalated"], id="failed_escalates"),
    ],
)
def test_run_case_logs_the_case_outcome_after_every_stage_event(
    tmp_path: Path, backoff_waits: list[float], replies: Replies, case_events: list[str]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*replies), backoff_waits.append)

    names = event_names(events, CASE_AND_STAGE_EVENTS)

    assert [name for name in names if name.startswith("case_")] == case_events
    assert names[-1] == case_events[-1]


def test_run_case_risk_scoring_failing_three_times_logs_the_escalation_as_an_error(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*RISK_FAILED), backoff_waits.append)

    (escalated,) = named(events, "case_escalated")

    expected = {
        "log_level": "error",
        "failed_stage": "risk_scoring",
        "attempts": 3,
        "reason": TIMEOUT_ERROR,
    }
    assert {key: escalated[key] for key in expected} == expected


def test_run_case_risk_scoring_failing_three_times_logs_no_stage_after_the_failure(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*RISK_FAILED), backoff_waits.append)

    assert _stage_events(events) == [
        ("stage_started", "intake_agent"),
        ("stage_completed", "intake_agent"),
        ("stage_started", "enrichment_agent"),
        ("stage_completed", "enrichment_agent"),
        ("stage_started", "risk_scoring_agent"),
    ]


def test_run_case_risk_scoring_failing_three_times_logs_no_applicant_data(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*RISK_FAILED), backoff_waits.append)

    assert [e for e in events if "Priya" in repr(e) or "Corolla" in repr(e)] == []


def test_run_case_intake_failing_three_times_logs_a_gate_failure_per_attempt(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*INTAKE_FAILED), backoff_waits.append)

    assert [g["agent"] for g in named(events, "gate_failed")] == ["intake_agent"] * 3


def test_run_case_schema_invalid_intake_quotes_the_value_in_no_log_event(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*INTAKE_SCHEMA_INVALID), backoff_waits.append)

    assert [e for e in events if "Priya" in repr(e)] == []


def test_run_case_schema_invalid_intake_quotes_the_value_nowhere_in_the_escalation(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*INTAKE_SCHEMA_INVALID), backoff_waits.append)

    assert record.escalation is not None
    assert "Priya" not in record.escalation.error


def test_run_case_schema_invalid_intake_names_the_failed_field_in_the_escalation(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    record, _ = run_complete(tmp_path, FakeClient(*INTAKE_SCHEMA_INVALID), backoff_waits.append)

    assert record.escalation is not None
    assert record.escalation.error.startswith("InvalidOutput: applicant.licence_years: ")


def test_run_case_intake_failing_three_times_logs_no_reply_text(
    tmp_path: Path, backoff_waits: list[float]
) -> None:
    _, events = run_complete(tmp_path, FakeClient(*INTAKE_FAILED), backoff_waits.append)

    assert [g for g in named(events, "gate_failed") if "not json" in repr(g)] == []
