"""The three mock applications differ clearly and each reaches its expected decision."""

from pathlib import Path

import pytest
from anthropic import AnthropicFoundry
from dotenv import load_dotenv

from underwriting.agents.enrichment import lookup_records
from underwriting.agents.intake import intake_agent
from underwriting.cases import load_cases
from underwriting.pipeline import run_case
from underwriting.state import Applicant, IntakeInput, IntakeOutput, PolicyRequest, Vehicle
from underwriting.tracing import StageTrace, read_trace

EXPECTED = {"low-risk": "approve", "high-risk": "deny", "borderline": "refer"}


def test_three_cases_with_three_different_expected_decisions() -> None:
    cases = load_cases()

    assert {case_id: case.expected_decision for case_id, case in cases.items()} == EXPECTED
    for case in cases.values():
        assert case.application["applicant"]["name"]
        assert case.application["vehicle"]["make"]


def test_borderline_case_omits_fields_the_other_two_give() -> None:
    cases = load_cases()
    complete = ("low-risk", "high-risk")

    for case_id in complete:
        assert "years_licensed" in cases[case_id].application["applicant"]
        assert "annual_mileage" in cases[case_id].application
    assert "years_licensed" not in cases["borderline"].application["applicant"]
    assert "annual_mileage" not in cases["borderline"].application


@pytest.mark.parametrize("case_id", list(EXPECTED))
def test_enrichment_fixture_knows_every_applicant(case_id: str) -> None:
    """Low and high risk have all three providers; borderline has no claims history."""
    application = load_cases()[case_id].application
    applicant = application["applicant"]
    # Intake output built by hand: the lookup needs no model call.
    intake = IntakeOutput(
        applicant=Applicant(full_name=applicant["name"], postcode=applicant["postcode"]),
        vehicle=Vehicle(),
        policy=PolicyRequest(),
        missing_fields=[],
    )

    sources = {record.source for record in lookup_records(intake)}

    if case_id == "borderline":
        assert sources == {"credit_band", "location_hazard"}
    else:
        assert sources == {"claims_history", "credit_band", "location_hazard"}


@pytest.mark.slow
@pytest.mark.eval
@pytest.mark.parametrize("case_id", list(EXPECTED))
def test_live_case_reaches_its_expected_decision(case_id: str, tmp_path: Path) -> None:
    load_dotenv()
    client = AnthropicFoundry(max_retries=0)
    case = load_cases()[case_id]

    record = run_case(
        case_id,
        case.application,
        client,
        cases_dir=tmp_path / "cases",
        traces_dir=tmp_path / "traces",
    )

    print(record.recommendation)
    assert record.decision == case.expected_decision
    entries = read_trace(tmp_path / "traces" / f"{case_id}.jsonl")
    assert [entry.status for entry in entries] == ["ok"] * 4
    assert all(entry.cost_usd is not None and entry.cost_usd > 0 for entry in entries)


@pytest.mark.slow
@pytest.mark.eval
def test_live_intake_reports_the_borderline_gaps(trace: StageTrace) -> None:
    load_dotenv()
    client = AnthropicFoundry(max_retries=0)
    application = load_cases()["borderline"].application

    output = intake_agent(IntakeInput(raw_application=application), client, trace)

    print(output)
    assert "applicant.licence_years" in output.missing_fields
    assert "policy.annual_mileage" in output.missing_fields
