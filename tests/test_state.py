from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from underwriting.state import (
    STAGES,
    Applicant,
    CaseRecord,
    Decision,
    EnrichmentInput,
    EnrichmentOutput,
    EnrichmentRecord,
    Escalation,
    Finding,
    IntakeOutput,
    PolicyRequest,
    RecommendationInput,
    RecommendationOutput,
    RiskFactor,
    RiskOutput,
    Vehicle,
)

ESCALATION = Escalation(failed_stage="intake", error="boom", attempts=3)


def _intake() -> IntakeOutput:
    return IntakeOutput(
        applicant=Applicant(
            full_name="Test Applicant",
            date_of_birth=date(1990, 5, 1),
            licence_years=10,
            postcode="AB1 2CD",
        ),
        vehicle=Vehicle(make="Ford", model="Focus", year=2019, estimated_value=9000.0),
        policy=PolicyRequest(coverage="comprehensive", annual_mileage=8000),
        missing_fields=[],
    )


def _without_mileage(missing_fields: list[str]) -> dict[str, object]:
    policy = {"coverage": "comprehensive", "annual_mileage": None}
    return _intake().model_dump() | {"policy": policy, "missing_fields": missing_fields}


def _record(record_id: str = "claims-001") -> EnrichmentRecord:
    return EnrichmentRecord(
        source="claims_history",
        record_id=record_id,
        fixture_version="v1",
        as_of=date(2026, 11, 1),
        data={"claims_last_5_years": 0},
    )


def _enrichment() -> EnrichmentOutput:
    return EnrichmentOutput(
        records=[_record()],
        findings=[Finding(text="No claims in five years", source_ids=["claims-001"])],
        data_gaps=[],
    )


def _risk() -> RiskOutput:
    return RiskOutput(
        factors=[RiskFactor(name="claims", score=10, note="clean history")],
        overall_score=20,
        rationale="Experienced driver, clean history.",
    )


def _recommendation(decision: Decision = "approve") -> RecommendationOutput:
    return RecommendationOutput(decision=decision, reasons=["low risk"])


def _case(**overrides: object) -> CaseRecord:
    fields: dict[str, object] = {
        "case_id": "case-001",
        "trace_id": "trace-001",
        "created_at": datetime(2026, 12, 1, tzinfo=UTC),
        "raw_application": {"name": "Test Applicant"},
    }
    return CaseRecord.model_validate(fields | overrides)


ALL_OK: dict[str, object] = dict.fromkeys(STAGES, "ok")

# Every field a completed, approved case carries. Guardrail tests change one thing at a time.
COMPLETED: dict[str, object] = {
    "status": "completed",
    "stage_status": ALL_OK,
    "intake": _intake(),
    "enrichment": _enrichment(),
    "risk": _risk(),
    "recommendation": _recommendation(),
    "decision": "approve",
}


# ---------- IntakeOutput ----------


def test_intake_output_valid_data_round_trips_through_json() -> None:
    intake = _intake()

    assert IntakeOutput.model_validate_json(intake.model_dump_json()) == intake


def test_intake_output_null_field_listed_as_missing_accepted() -> None:
    intake = IntakeOutput.model_validate(_without_mileage(["policy.annual_mileage"]))

    assert intake.missing_fields == ["policy.annual_mileage"]


@pytest.mark.parametrize(
    "missing",
    [
        [],
        ["policy.annual_mileage", "vehicle.year"],
        ["policy.annual_mileage", "policy.annual_mileage"],
        ["policy.annual_mileage", "applicant.shoe_size"],
    ],
    ids=["null-field-not-listed", "field-with-a-value-listed", "duplicate", "unknown-name"],
)
def test_intake_output_missing_fields_differing_from_the_null_fields_raises(
    missing: list[str],
) -> None:
    with pytest.raises(ValidationError, match="missing_fields must list exactly"):
        IntakeOutput.model_validate(_without_mileage(missing))


# ---------- EnrichmentRecord ----------


def test_enrichment_record_missing_as_of_raises() -> None:
    with pytest.raises(ValidationError):
        EnrichmentRecord.model_validate(_record().model_dump(exclude={"as_of"}))


# ---------- EnrichmentOutput ----------


def test_enrichment_output_valid_data_round_trips_through_json() -> None:
    enrichment = _enrichment()

    assert EnrichmentOutput.model_validate_json(enrichment.model_dump_json()) == enrichment


def test_enrichment_output_finding_citing_unknown_record_raises() -> None:
    with pytest.raises(ValidationError):
        EnrichmentOutput(
            records=[_record()],
            findings=[Finding(text="x", source_ids=["mvr-999"])],
            data_gaps=[],
        )


def test_enrichment_output_duplicate_record_ids_raises() -> None:
    with pytest.raises(ValidationError):
        EnrichmentOutput(records=[_record(), _record()], findings=[], data_gaps=[])


# ---------- RiskFactor ----------


def test_risk_factor_score_above_100_raises() -> None:
    with pytest.raises(ValidationError):
        RiskFactor(name="claims", score=101, note="")


# ---------- RiskOutput ----------


def test_risk_output_valid_data_round_trips_through_json() -> None:
    risk = _risk()

    assert RiskOutput.model_validate_json(risk.model_dump_json()) == risk


@pytest.mark.parametrize("score", [101, -1], ids=["above-100", "below-0"])
def test_risk_output_overall_score_out_of_range_raises(score: int) -> None:
    with pytest.raises(ValidationError):
        RiskOutput.model_validate(_risk().model_dump() | {"overall_score": score})


def test_risk_output_assignment_after_construction_raises() -> None:
    # Sections are frozen: a section is written once.
    with pytest.raises(ValidationError):
        _risk().overall_score = 99  # type: ignore[misc]


# ---------- RecommendationOutput ----------


def test_recommendation_output_valid_data_round_trips_through_json() -> None:
    recommendation = _recommendation()

    assert (
        RecommendationOutput.model_validate_json(recommendation.model_dump_json()) == recommendation
    )


def test_recommendation_output_unknown_decision_raises() -> None:
    with pytest.raises(ValidationError):
        RecommendationOutput.model_validate({"decision": "maybe", "reasons": ["x"]})


def test_recommendation_output_empty_reasons_raises() -> None:
    with pytest.raises(ValidationError):
        RecommendationOutput(decision="approve", reasons=[])


# ---------- EnrichmentInput ----------


def test_enrichment_input_risk_section_raises() -> None:
    with pytest.raises(ValidationError):
        EnrichmentInput.model_validate({"intake": _intake(), "risk": _risk()})


# ---------- RecommendationInput ----------


def test_recommendation_input_findings_only_kept() -> None:
    findings = _enrichment().findings

    recommendation_input = RecommendationInput(intake=_intake(), findings=findings, risk=_risk())

    assert recommendation_input.findings == findings


def test_recommendation_input_whole_enrichment_section_raises() -> None:
    with pytest.raises(ValidationError):
        RecommendationInput.model_validate(
            {"intake": _intake(), "enrichment": _enrichment(), "risk": _risk()}
        )


# ---------- CaseRecord ----------


def test_case_record_fresh_status_in_progress() -> None:
    assert _case().status == "in_progress"


def test_case_record_fresh_all_stages_pending() -> None:
    assert _case().stage_status == dict.fromkeys(STAGES, "pending")


def test_case_record_fresh_no_decision_or_escalation() -> None:
    fresh = _case()

    assert (fresh.decision, fresh.escalation) == (None, None)


def test_case_record_escalated_with_refer_accepted() -> None:
    escalation = Escalation(failed_stage="risk_scoring", error="timeout", attempts=3)

    escalated = _case(status="escalated", decision="refer", escalation=escalation)

    assert escalated.status == "escalated"


@pytest.mark.parametrize(
    ("overrides", "rule"),
    [
        ({"stage_status": {"intake": "ok"}}, "exactly the four stages"),
        ({"status": "escalated", "decision": "refer"}, "an escalated case needs"),
        (COMPLETED | {"status": "escalated", "escalation": ESCALATION}, "an escalated case needs"),
        ({"escalation": ESCALATION}, "requires status escalated"),
        (COMPLETED | {"recommendation": None}, "approve or deny needs"),
        (COMPLETED | {"decision": "deny"}, "approve or deny needs"),
        (COMPLETED | {"status": "in_progress"}, "approve or deny needs"),
        (COMPLETED | {"risk": None}, "a completed case needs"),
        (
            COMPLETED | {"stage_status": ALL_OK | {"risk_scoring": "failed"}},
            "a completed case needs",
        ),
        (COMPLETED | {"decision": None}, "a completed case needs"),
        ({"decision": "refer"}, "a case in progress has no decision"),
        (COMPLETED | {"decision": "refer"}, "decision_overrides must explain"),
        (COMPLETED | {"decision_overrides": ["x"]}, "decision_overrides must explain"),
    ],
    ids=[
        "stage-missing",
        "escalated-without-escalation",
        "escalated-with-approve",
        "escalation-while-in-progress",
        "approve-without-recommendation",
        "deny-contradicts-recommendation",
        "approve-while-in-progress",
        "completed-without-a-risk-section",
        "completed-with-a-failed-stage",
        "completed-without-a-decision",
        "in-progress-with-a-decision",
        "refer-differs-from-recommendation-unexplained",
        "override-on-a-decision-that-stands",
    ],
)
def test_case_record_guardrail_breach_raises_naming_the_rule(
    overrides: dict[str, object], rule: str
) -> None:
    with pytest.raises(ValidationError, match=rule):
        _case(**overrides)


def test_case_record_overridden_approve_with_its_reason_accepted() -> None:
    referred = _case(**COMPLETED | {"decision": "refer", "decision_overrides": ["score too high"]})

    assert referred.decision == "refer"


# ---------- CaseRecord sections ----------

SECTIONS = [
    ("intake", _intake()),
    ("enrichment", _enrichment()),
    ("risk", _risk()),
    ("recommendation", _recommendation()),
]
SECTION_IDS = [name for name, _ in SECTIONS]


@pytest.mark.parametrize(("section", "value"), SECTIONS, ids=SECTION_IDS)
def test_case_record_empty_section_assignment_accepted(section: str, value: object) -> None:
    record = _case()

    setattr(record, section, value)

    assert getattr(record, section) == value


@pytest.mark.parametrize(("section", "value"), SECTIONS, ids=SECTION_IDS)
def test_case_record_written_section_assigned_again_raises(section: str, value: object) -> None:
    record = _case(**{section: value})

    with pytest.raises(AttributeError):
        setattr(record, section, value)


# ---------- CaseRecord.checked_json ----------


def test_checked_json_valid_record_loads_back_equal() -> None:
    completed = _case(**COMPLETED)

    assert CaseRecord.model_validate_json(completed.checked_json()) == completed


def test_checked_json_record_assigned_into_a_breach_raises() -> None:
    # Assignment does not run the guardrails, so a save must.
    escalated = _case(status="escalated", decision="refer", escalation=ESCALATION)
    escalated.decision = "approve"

    with pytest.raises(ValidationError, match="an escalated case needs"):
        escalated.checked_json()


def test_case_record_unknown_field_raises() -> None:
    with pytest.raises(ValidationError):
        _case(notes="smuggled")


# ---------- CaseRecord.case_id ----------


@pytest.mark.parametrize(
    "case_id",
    ["low-risk", "case_001", "7", "a" * 64],
    ids=["hyphen", "underscore", "one-digit", "64-characters"],
)
def test_case_record_file_safe_case_id_accepted(case_id: str) -> None:
    assert _case(case_id=case_id).case_id == case_id


@pytest.mark.parametrize(
    "case_id",
    ["../../tmp/x", "a/b", "-starts-with-hyphen", "", "a" * 65, "case 001", "case.json", "zoë"],
    ids=[
        "parent-path",
        "slash",
        "leading-hyphen",
        "empty",
        "65-characters",
        "space",
        "dot",
        "non-ascii",
    ],
)
def test_case_record_case_id_unsafe_as_a_file_name_raises(case_id: str) -> None:
    with pytest.raises(ValidationError):
        _case(case_id=case_id)
