"""Enrichment agent: code looks up mock provider data, one model call summarises it."""

from collections.abc import Callable
from datetime import date
from importlib.resources import files
from typing import Any

from pydantic import BaseModel

from underwriting.state import Applicant, EnrichmentRecord, IntakeOutput


class _FixtureEntry(BaseModel):
    record_id: str
    data: dict[str, Any]


class _Fixture(BaseModel):
    fixture_version: str
    as_of: date
    providers: dict[str, dict[str, _FixtureEntry]]


_FIXTURE = _Fixture.model_validate_json(
    (files("underwriting") / "fixtures" / "enrichment.json").read_text()
)


def _outward_code(postcode: str | None) -> str | None:
    return postcode.split()[0] if postcode else None


# Which intake value keys each mock provider. Hazard data is per postcode area, not per person.
_PROVIDER_KEYS: dict[str, Callable[[Applicant], str | None]] = {
    "claims_history": lambda applicant: applicant.full_name,
    "credit_band": lambda applicant: applicant.full_name,
    "location_hazard": lambda applicant: _outward_code(applicant.postcode),
}


def lookup_records(intake: IntakeOutput) -> list[EnrichmentRecord]:
    """One record per provider that has data for this applicant. No model call."""
    records = []
    for source, key_of in _PROVIDER_KEYS.items():
        key = key_of(intake.applicant)
        entry = _FIXTURE.providers[source].get(key) if key else None
        if entry is not None:
            records.append(
                EnrichmentRecord(
                    source=source,
                    record_id=entry.record_id,
                    fixture_version=_FIXTURE.fixture_version,
                    as_of=_FIXTURE.as_of,
                    data=entry.data,
                )
            )
    return records
