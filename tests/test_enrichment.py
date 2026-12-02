"""run_enrichment looks up mock provider records in code, then one model call summarises them."""

from datetime import date

from underwriting.agents.enrichment import lookup_records
from underwriting.state import Applicant, IntakeOutput, PolicyRequest, Vehicle

PRIYA = IntakeOutput(
    applicant=Applicant(
        full_name="Priya Shah",
        date_of_birth=date(1988, 3, 14),
        licence_years=12,
        postcode="SW1A 1AA",
    ),
    vehicle=Vehicle(make="Toyota", model="Corolla", year=2020, estimated_value=14500.0),
    policy=PolicyRequest(coverage="comprehensive", annual_mileage=None),
    missing_fields=["policy.annual_mileage"],
)

PRIYA_RECORD_IDS = {
    "claims_history": "claims-001",
    "credit_band": "credit-001",
    "location_hazard": "loc-SW1A",
}


def with_applicant(intake: IntakeOutput, **changes: str | None) -> IntakeOutput:
    return intake.model_copy(update={"applicant": intake.applicant.model_copy(update=changes)})


def test_lookup_returns_one_record_per_provider_with_lineage() -> None:
    records = lookup_records(PRIYA)

    assert {r.source: r.record_id for r in records} == PRIYA_RECORD_IDS
    for record in records:
        assert record.fixture_version == "2026-12-01"
        assert record.as_of == date(2026, 11, 30)
        assert record.data


def test_lookup_omits_providers_with_no_data() -> None:
    nobody = with_applicant(PRIYA, full_name="Nobody Known", postcode="ZZ9 9ZZ")
    assert lookup_records(nobody) == []

    moved = with_applicant(PRIYA, postcode="ZZ9 9ZZ")
    assert {r.source for r in lookup_records(moved)} == {"claims_history", "credit_band"}

    anonymous = with_applicant(PRIYA, full_name=None)
    assert {r.source for r in lookup_records(anonymous)} == {"location_hazard"}
