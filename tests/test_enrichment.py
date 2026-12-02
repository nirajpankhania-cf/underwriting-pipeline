"""enrichment_agent looks up mock provider records in code, then one model call summarises them."""

import json
from datetime import date

import pytest
from anthropic import AnthropicFoundry
from dotenv import load_dotenv
from fakes import FakeClient

from underwriting.agents.enrichment import enrichment_agent, lookup_records
from underwriting.llm import AgentFailure
from underwriting.state import (
    Applicant,
    EnrichmentInput,
    Finding,
    IntakeOutput,
    PolicyRequest,
    Vehicle,
)
from underwriting.tracing import StageTrace, read_trace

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

CANNED_REPLY = """{
  "findings": [
    {"text": "No claims in the last five years.", "source_ids": ["claims-001"]},
    {"text": "Medium theft rate for the SW1A area.", "source_ids": ["loc-SW1A"]}
  ],
  "data_gaps": ["policy.annual_mileage was not given"]
}"""

NO_RECORDS_REPLY = """{
  "findings": [],
  "data_gaps": ["claims_history", "credit_band", "location_hazard", "policy.annual_mileage"]
}"""


def with_applicant(intake: IntakeOutput, **changes: str | None) -> IntakeOutput:
    return intake.model_copy(update={"applicant": intake.applicant.model_copy(update=changes)})


def sent_message(client: FakeClient) -> dict[str, object]:
    assert len(client.calls) == 1
    (message,) = client.calls[0]["messages"]
    assert message["role"] == "user"
    return dict(json.loads(message["content"]))


@pytest.fixture
def fake_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")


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

    blank_postcode = with_applicant(PRIYA, postcode="  ")
    assert {r.source for r in lookup_records(blank_postcode)} == {"claims_history", "credit_band"}


def test_summarises_looked_up_records_in_one_call(fake_model_name: None, trace: StageTrace) -> None:
    client = FakeClient(CANNED_REPLY)

    output = enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    assert {r.source: r.record_id for r in output.records} == PRIYA_RECORD_IDS
    assert output.findings == [
        Finding(text="No claims in the last five years.", source_ids=["claims-001"]),
        Finding(text="Medium theft rate for the SW1A area.", source_ids=["loc-SW1A"]),
    ]
    assert output.data_gaps == ["policy.annual_mileage was not given"]
    sent = sent_message(client)
    assert sent["providers_without_data"] == []
    for record_id in PRIYA_RECORD_IDS.values():
        assert record_id in json.dumps(sent["records"])


def test_unknown_applicant_gets_no_records_and_model_is_told(
    fake_model_name: None, trace: StageTrace
) -> None:
    client = FakeClient(NO_RECORDS_REPLY)
    nobody = with_applicant(PRIYA, full_name="Nobody Known", postcode="ZZ9 9ZZ")

    output = enrichment_agent(EnrichmentInput(intake=nobody), client, trace)

    assert output.records == []
    assert output.findings == []
    sent = sent_message(client)
    assert sent["records"] == []
    assert sent["providers_without_data"] == ["claims_history", "credit_band", "location_hazard"]


@pytest.mark.parametrize(
    "reply",
    ["not json", CANNED_REPLY.replace("claims-001", "claims-999")],
    ids=["not-json", "cites-record-not-looked-up"],
)
def test_rejects_reply_that_is_not_valid_enrichment(
    fake_model_name: None, trace: StageTrace, reply: str, backoff_waits: list[float]
) -> None:
    client = FakeClient(reply, reply, reply)
    with pytest.raises(AgentFailure):
        enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace, sleep=backoff_waits.append)
    assert [entry.status for entry in read_trace(trace.path)] == ["invalid_output"] * 3


@pytest.mark.slow
@pytest.mark.eval
def test_live_model_summarises_priya_shah_records(trace: StageTrace) -> None:
    load_dotenv()
    client = AnthropicFoundry(max_retries=0)

    output = enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    print(output)
    assert len(output.findings) >= 1
    assert any("mileage" in gap for gap in output.data_gaps)
