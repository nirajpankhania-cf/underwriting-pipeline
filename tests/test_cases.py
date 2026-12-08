from datetime import date
from pathlib import Path
from typing import Any

import pytest
from conftest import ROOT, FakeClient, make_trace

from underwriting.agents.enrichment import lookup_records
from underwriting.agents.intake import intake_agent
from underwriting.cases import load_cases
from underwriting.foundry import FoundryAdapter
from underwriting.llm import detect_env
from underwriting.pipeline import run_case
from underwriting.state import (
    INTAKE_FIELDS,
    STAGES,
    Applicant,
    CaseRecord,
    IntakeInput,
    IntakeOutput,
    PolicyRequest,
    Vehicle,
)
from underwriting.tracing import TraceEntry, read_trace

EXPECTED = {"low-risk": "approve", "high-risk": "deny", "borderline": "refer"}
CASE_IDS = list(EXPECTED)
COMPLETE = ["low-risk", "high-risk"]
# The two fields the borderline application leaves out, as dotted paths.
OPTIONAL = {"applicant.years_licensed", "annual_mileage"}
ALL_SOURCES = {"claims_history", "credit_band", "location_hazard"}
GAPS = ["applicant.licence_years", "policy.annual_mileage"]
# The only fields _intake_for fills: the enrichment lookup reads nothing else.
GIVEN = ("applicant.full_name", "applicant.date_of_birth", "applicant.postcode")
RealRun = tuple[CaseRecord, list[TraceEntry]]


def _optional_fields_given(application: dict[str, Any]) -> set[str]:
    applicant = {f"applicant.{key}" for key in application["applicant"]}
    return OPTIONAL & (applicant | set(application))


def _intake_for(case_id: str) -> IntakeOutput:
    # Built by hand from the raw application: the lookup needs no model call.
    applicant = load_cases()[case_id].application["applicant"]
    return IntakeOutput(
        applicant=Applicant(
            full_name=applicant["name"],
            date_of_birth=date.fromisoformat(applicant["dob"]),
            postcode=applicant["postcode"],
        ),
        vehicle=Vehicle(),
        policy=PolicyRequest(),
        missing_fields=[name for name in INTAKE_FIELDS if name not in GIVEN],
    )


def _score(record: CaseRecord) -> int:
    if record.risk is None:
        raise ValueError(f"{record.case_id} has no risk score: {record.escalation}")
    return record.risk.overall_score


def _run_real(case_id: str, client: FoundryAdapter, root: Path) -> RealRun:
    application = load_cases()[case_id].application
    record = run_case(
        case_id, application, client, cases_dir=root / "cases", traces_dir=root / "traces"
    )
    return record, read_trace(root / "traces" / f"{case_id}.jsonl")


# ---------- load_cases ----------


def test_load_cases_three_cases_map_to_three_different_decisions() -> None:
    cases = load_cases()

    assert {case_id: case.expected_decision for case_id, case in cases.items()} == EXPECTED


@pytest.mark.parametrize("case_id", CASE_IDS, ids=CASE_IDS)
def test_load_cases_every_case_has_an_applicant_name(case_id: str) -> None:
    assert load_cases()[case_id].application["applicant"]["name"]


@pytest.mark.parametrize("case_id", CASE_IDS, ids=CASE_IDS)
def test_load_cases_every_case_has_a_vehicle_make(case_id: str) -> None:
    assert load_cases()[case_id].application["vehicle"]["make"]


@pytest.mark.parametrize("case_id", COMPLETE, ids=COMPLETE)
def test_load_cases_complete_case_gives_both_optional_fields(case_id: str) -> None:
    assert _optional_fields_given(load_cases()[case_id].application) == OPTIONAL


def test_load_cases_borderline_case_omits_both_optional_fields() -> None:
    assert _optional_fields_given(load_cases()["borderline"].application) == set()


# ---------- lookup_records ----------


@pytest.mark.parametrize(
    ("case_id", "sources"),
    [
        ("low-risk", ALL_SOURCES),
        ("high-risk", ALL_SOURCES),
        ("borderline", ALL_SOURCES - {"claims_history"}),
    ],
    ids=CASE_IDS,
)
def test_lookup_records_mock_applicant_finds_its_fixture_sources(
    case_id: str, sources: set[str]
) -> None:
    assert {record.source for record in lookup_records(_intake_for(case_id))} == sources


# ---------- run_case: the committed sample traces ----------


@pytest.mark.parametrize("case_id", CASE_IDS, ids=CASE_IDS)
def test_run_case_sample_trace_replies_reach_the_expected_decision(
    case_id: str, tmp_path: Path
) -> None:
    # The replies the real model gave, replayed: the gate and the code rules must accept them.
    entries = read_trace(ROOT / "docs" / "sample_traces" / f"{case_id}.jsonl")
    client = FakeClient(*(entry.output or "" for entry in entries))

    record = run_case(
        case_id, load_cases()[case_id].application, client, cases_dir=tmp_path, traces_dir=tmp_path
    )

    assert (record.status, record.decision) == ("completed", EXPECTED[case_id])


# ---------- real model (slow) ----------


@pytest.fixture(scope="module")
def real_runs(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, RealRun]:
    client = FoundryAdapter()
    root = tmp_path_factory.mktemp("runs")
    return {case_id: _run_real(case_id, client, root) for case_id in CASE_IDS}


@pytest.fixture(scope="module")
def real_borderline_intake(tmp_path_factory: pytest.TempPathFactory) -> IntakeOutput:
    client = FoundryAdapter()
    trace = make_trace(tmp_path_factory.mktemp("trace") / "x.jsonl", detect_env(client))
    application = load_cases()["borderline"].application
    return intake_agent(IntakeInput(raw_application=application), client, trace)


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.parametrize("case_id", CASE_IDS, ids=CASE_IDS)
def test_real_run_case_reaches_the_expected_decision(
    real_runs: dict[str, RealRun], case_id: str
) -> None:
    record, _ = real_runs[case_id]

    assert record.decision == load_cases()[case_id].expected_decision


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.parametrize("case_id", CASE_IDS, ids=CASE_IDS)
def test_real_run_case_every_stage_ends_ok(real_runs: dict[str, RealRun], case_id: str) -> None:
    # A transient timeout that a retry recovers is fine; a stage that never answered is not.
    record, _ = real_runs[case_id]

    assert record.stage_status == dict.fromkeys(STAGES, "ok")


@pytest.mark.slow
@pytest.mark.eval
def test_real_run_case_low_risk_scores_below_high_risk(real_runs: dict[str, RealRun]) -> None:
    low, _ = real_runs["low-risk"]
    high, _ = real_runs["high-risk"]

    assert _score(low) < _score(high)


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.parametrize("case_id", CASE_IDS, ids=CASE_IDS)
def test_real_run_case_every_attempt_has_a_positive_cost(
    real_runs: dict[str, RealRun], case_id: str
) -> None:
    _, entries = real_runs[case_id]

    assert all(entry.cost_usd is not None and entry.cost_usd > 0 for entry in entries)


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.parametrize("gap", GAPS, ids=["licence_years", "annual_mileage"])
def test_real_intake_agent_borderline_reports_the_gap(
    real_borderline_intake: IntakeOutput, gap: str
) -> None:
    assert gap in real_borderline_intake.missing_fields
