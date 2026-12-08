"""Enrichment agent: code looks up mock provider data, one model call summarises it."""

import json
import time
from collections.abc import Callable
from datetime import date
from importlib.resources import files
from typing import Any

from pydantic import BaseModel, ValidationInfo, model_validator

from underwriting.llm import LLMClient, Sleep, call_llm
from underwriting.state import (
    Applicant,
    EnrichmentInput,
    EnrichmentOutput,
    EnrichmentRecord,
    Finding,
    IntakeOutput,
)
from underwriting.tracing import StageTrace

PROMPT_VERSION = "enrichment-v1"

SYSTEM_PROMPT = """You are the enrichment step of a personal auto insurance underwriting pipeline.
The user sends JSON with "intake" (the normalised application and its missing_fields), "records"
(data already fetched from mock providers, each with a record_id) and "providers_without_data".
Reply with this exact JSON shape:

{
  "findings": [{"text": "one sentence an underwriter needs", "source_ids": ["record_id"]}],
  "data_gaps": ["string"]
}

Rules:
- Every finding cites one or more record_id values from records. Never invent data or ids.
- Report only what bears on underwriting risk, good or bad.
- Add one data gap per provider in providers_without_data and per name in intake.missing_fields.
- Reply with the JSON object only. No prose, no code fences.
"""


class _FixtureEntry(BaseModel):
    record_id: str
    data: dict[str, Any]


class _Fixture(BaseModel):
    fixture_version: str
    as_of: date
    providers: dict[str, dict[str, _FixtureEntry]]


_FIXTURE = _Fixture.model_validate_json(
    (files("underwriting") / "fixtures" / "enrichment.json").read_text(encoding="utf-8")
)


def _outward_code(postcode: str | None) -> str | None:
    parts = postcode.split() if postcode else []
    return parts[0] if parts else None


def _person_key(applicant: Applicant) -> str | None:
    """Name and date of birth together: a name alone can be someone else's."""
    if applicant.full_name is None or applicant.date_of_birth is None:
        return None
    return f"{applicant.full_name}|{applicant.date_of_birth.isoformat()}"


# Which intake value keys each mock provider. Hazard data is per postcode area, not per person.
_PROVIDER_KEYS: dict[str, Callable[[Applicant], str | None]] = {
    "claims_history": _person_key,
    "credit_band": _person_key,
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


def providers_without_data(records: list[EnrichmentRecord]) -> list[str]:
    """The providers with no record here. Code works this out; the model's data_gaps cannot."""
    found = {record.source for record in records}
    return [name for name in _PROVIDER_KEYS if name not in found]


class _EnrichmentReply(BaseModel):
    """What the model returns. Records never pass through the model, so they are not here."""

    findings: list[Finding]
    data_gaps: list[str]

    @model_validator(mode="after")
    def findings_cite_looked_up_records(self, info: ValidationInfo) -> "_EnrichmentReply":
        """Part of the gate: a finding may only cite a record this call looked up."""
        known = set(info.context["record_ids"]) if info.context else set()
        cited = {rid for finding in self.findings for rid in finding.source_ids}
        unknown = sorted(cited - known)
        if unknown:
            raise ValueError(f"findings cite record_ids that were not looked up: {unknown}")
        return self


def enrichment_agent(
    data: EnrichmentInput, client: LLMClient, trace: StageTrace, *, sleep: Sleep = time.sleep
) -> EnrichmentOutput:
    """Look up records, then one model call for findings and gaps. Raises AgentFailure."""
    records = lookup_records(data.intake)
    record_ids = [record.record_id for record in records]
    user = {
        "intake": data.intake.model_dump(mode="json"),
        "records": [record.model_dump(mode="json") for record in records],
        "providers_without_data": providers_without_data(records),
    }
    result = call_llm(
        client,
        system=SYSTEM_PROMPT,
        user=json.dumps(user),
        output_model=_EnrichmentReply,
        max_tokens=1024,
        trace=trace,
        prompt_version=PROMPT_VERSION,
        sleep=sleep,
        source_ids=record_ids,
        context={"record_ids": record_ids},
    )
    return EnrichmentOutput(
        records=records, findings=result.output.findings, data_gaps=result.output.data_gaps
    )
