"""The state models accept valid data and reject what the design forbids."""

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


def intake() -> IntakeOutput:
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


def record(record_id: str = "claims-001") -> EnrichmentRecord:
    return EnrichmentRecord(
        source="claims_history",
        record_id=record_id,
        fixture_version="v1",
        as_of=date(2026, 11, 1),
        data={"claims_last_5_years": 0},
    )


def enrichment() -> EnrichmentOutput:
    return EnrichmentOutput(
        records=[record()],
        findings=[Finding(text="No claims in five years", source_ids=["claims-001"])],
        data_gaps=[],
    )


def risk() -> RiskOutput:
    return RiskOutput(
        factors=[RiskFactor(name="claims", score=10, note="clean history")],
        overall_score=20,
        rationale="Experienced driver, clean history.",
    )


def recommendation(decision: Decision = "approve") -> RecommendationOutput:
    return RecommendationOutput(decision=decision, reasons=["low risk"])


def case(**overrides: object) -> CaseRecord:
    fields: dict[str, object] = {
        "case_id": "case-001",
        "trace_id": "trace-001",
        "created_at": datetime(2026, 12, 1, tzinfo=UTC),
        "raw_application": {"name": "Test Applicant"},
    }
    return CaseRecord.model_validate(fields | overrides)


def test_valid_outputs_are_accepted() -> None:
    intake()
    enrichment()
    risk()
    recommendation()


def test_fresh_case_has_all_stages_pending_and_no_outcome() -> None:
    fresh = case()
    assert fresh.status == "in_progress"
    assert fresh.stage_status == dict.fromkeys(STAGES, "pending")
    assert fresh.decision is None
    assert fresh.escalation is None


def test_completed_case_round_trips_through_json() -> None:
    completed = case(
        status="completed",
        stage_status=dict.fromkeys(STAGES, "ok"),
        intake=intake(),
        enrichment=enrichment(),
        risk=risk(),
        recommendation=recommendation(),
        decision="approve",
    )
    assert CaseRecord.model_validate_json(completed.model_dump_json()) == completed


def test_escalated_case_is_accepted_with_refer() -> None:
    case(
        status="escalated",
        decision="refer",
        escalation=Escalation(failed_stage="risk_scoring", error="timeout", attempts=3),
    )


@pytest.mark.parametrize("score", [101, -1])
def test_risk_rejects_overall_score_out_of_range(score: int) -> None:
    with pytest.raises(ValidationError):
        RiskOutput.model_validate(risk().model_dump() | {"overall_score": score})


def test_risk_rejects_factor_score_above_100() -> None:
    with pytest.raises(ValidationError):
        RiskFactor(name="claims", score=101, note="")


def test_recommendation_rejects_unknown_decision() -> None:
    with pytest.raises(ValidationError):
        RecommendationOutput.model_validate({"decision": "maybe", "reasons": ["x"]})


def test_recommendation_rejects_empty_reasons() -> None:
    with pytest.raises(ValidationError):
        RecommendationOutput(decision="approve", reasons=[])


@pytest.mark.parametrize(
    "missing",
    [["applicant.shoe_size"], ["vehicle.year", "vehicle.year"]],
    ids=["unknown-name", "duplicate"],
)
def test_intake_rejects_bad_missing_fields(missing: list[str]) -> None:
    with pytest.raises(ValidationError):
        IntakeOutput.model_validate(intake().model_dump() | {"missing_fields": missing})


def test_intake_accepts_known_missing_fields() -> None:
    IntakeOutput.model_validate(
        intake().model_dump() | {"missing_fields": ["applicant.postcode", "vehicle.year"]}
    )


def test_enrichment_rejects_finding_citing_unknown_record() -> None:
    with pytest.raises(ValidationError):
        EnrichmentOutput(
            records=[record()],
            findings=[Finding(text="x", source_ids=["mvr-999"])],
            data_gaps=[],
        )


def test_enrichment_rejects_duplicate_record_ids() -> None:
    with pytest.raises(ValidationError):
        EnrichmentOutput(records=[record(), record()], findings=[], data_gaps=[])


def test_enrichment_record_requires_as_of() -> None:
    with pytest.raises(ValidationError):
        EnrichmentRecord.model_validate(record().model_dump(exclude={"as_of"}))


def test_enrichment_input_rejects_section_it_may_not_read() -> None:
    with pytest.raises(ValidationError):
        EnrichmentInput(intake=intake(), risk=risk())  # type: ignore[call-arg]


def test_recommendation_input_rejects_whole_enrichment_section() -> None:
    with pytest.raises(ValidationError):
        RecommendationInput(intake=intake(), enrichment=enrichment(), risk=risk())  # type: ignore[call-arg]


def test_recommendation_input_accepts_findings_only() -> None:
    RecommendationInput(intake=intake(), findings=enrichment().findings, risk=risk())


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "escalated", "decision": "refer"},
        {
            "status": "escalated",
            "decision": "approve",
            "escalation": Escalation(failed_stage="intake", error="boom", attempts=3),
        },
        {"escalation": Escalation(failed_stage="intake", error="boom", attempts=3)},
        {"decision": "approve"},
        {"decision": "deny", "recommendation": recommendation("approve")},
        {"status": "completed"},
        {"stage_status": {"intake": "ok"}},
    ],
    ids=[
        "escalated-without-escalation",
        "escalation-with-approve",
        "escalation-while-in-progress",
        "approve-without-recommendation",
        "deny-contradicts-recommendation",
        "completed-without-recommendation",
        "stage-missing",
    ],
)
def test_case_record_rejects_guardrail_breaches(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        case(**overrides)


def test_case_record_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        case(notes="smuggled")


def test_section_rejects_assignment_after_construction() -> None:
    with pytest.raises(ValidationError):
        risk().overall_score = 99  # type: ignore[misc]
