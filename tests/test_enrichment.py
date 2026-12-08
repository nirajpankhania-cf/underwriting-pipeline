import json
from datetime import date
from importlib.resources import files

import pytest
from conftest import ENRICHMENT_REPLY, PRIYA, PRIYA_RECORD_IDS, FakeClient, make_trace

from underwriting.agents.enrichment import SYSTEM_PROMPT, enrichment_agent, lookup_records
from underwriting.costs import BUDGET
from underwriting.foundry import FoundryAdapter
from underwriting.llm import AgentFailure, detect_env
from underwriting.state import EnrichmentInput, EnrichmentOutput, Finding, IntakeOutput
from underwriting.tracing import StageTrace, read_trace

NO_RECORDS_REPLY = """{
  "findings": [],
  "data_gaps": ["claims_history", "credit_band", "location_hazard", "policy.annual_mileage"]
}"""

ALL_PROVIDERS = ["claims_history", "credit_band", "location_hazard"]

# The fixture file as JSON, read directly: lineage must carry what the file says.
FIXTURE = json.loads(
    (files("underwriting") / "fixtures" / "enrichment.json").read_text(encoding="utf-8")
)

# Applicant changes that make a provider lose its match, and the providers that still have data.
PARTIAL_MATCHES = [
    ({"full_name": "Nobody Known", "postcode": "ZZ9 9ZZ"}, set()),
    ({"postcode": "ZZ9 9ZZ"}, {"claims_history", "credit_band"}),
    ({"full_name": None}, {"location_hazard"}),
    ({"postcode": "  "}, {"claims_history", "credit_band"}),
    ({"date_of_birth": date(1961, 5, 2)}, {"location_hazard"}),
    ({"date_of_birth": None}, {"location_hazard"}),
]
PARTIAL_MATCH_IDS = [
    "nobody-known",
    "moved-away",
    "no-name",
    "blank-postcode",
    "namesake-born-another-day",
    "no-date-of-birth",
]

INVALID_REPLIES = ["not json", ENRICHMENT_REPLY.replace("claims-001", "claims-999")]
INVALID_REPLY_IDS = ["not-json", "cites-record-not-looked-up"]


def _with_applicant(intake: IntakeOutput, **changes: str | date | None) -> IntakeOutput:
    return intake.model_copy(update={"applicant": intake.applicant.model_copy(update=changes)})


NOBODY = _with_applicant(PRIYA, full_name="Nobody Known", postcode="ZZ9 9ZZ")


@pytest.fixture(scope="module")
def real_enrichment_output(tmp_path_factory: pytest.TempPathFactory) -> EnrichmentOutput:
    # One paid call for the whole real-model section.
    client = FoundryAdapter()
    trace = make_trace(tmp_path_factory.mktemp("trace") / "enrichment.jsonl", detect_env(client))
    return enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)


# ---------- lookup_records ----------


def test_lookup_records_returns_one_record_per_provider() -> None:
    assert {r.source: r.record_id for r in lookup_records(PRIYA)} == PRIYA_RECORD_IDS


def test_lookup_records_stamps_fixture_version_on_every_record() -> None:
    assert {r.fixture_version for r in lookup_records(PRIYA)} == {FIXTURE["fixture_version"]}


def test_lookup_records_stamps_as_of_date_on_every_record() -> None:
    assert {r.as_of for r in lookup_records(PRIYA)} == {date.fromisoformat(FIXTURE["as_of"])}


def test_lookup_records_every_record_has_data() -> None:
    assert [bool(r.data) for r in lookup_records(PRIYA)] == [True] * len(PRIYA_RECORD_IDS)


@pytest.mark.parametrize(("changes", "expected"), PARTIAL_MATCHES, ids=PARTIAL_MATCH_IDS)
def test_lookup_records_omits_providers_with_no_data(
    changes: dict[str, str | date | None], expected: set[str]
) -> None:
    intake = _with_applicant(PRIYA, **changes)

    assert {r.source for r in lookup_records(intake)} == expected


# ---------- enrichment_agent ----------


def test_enrichment_agent_returns_looked_up_records(trace: StageTrace) -> None:
    client = FakeClient(ENRICHMENT_REPLY)

    output = enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    assert {r.source: r.record_id for r in output.records} == PRIYA_RECORD_IDS


def test_enrichment_agent_returns_findings_from_reply(trace: StageTrace) -> None:
    client = FakeClient(ENRICHMENT_REPLY)

    output = enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    assert output.findings == [
        Finding(text="No claims in the last five years.", source_ids=["claims-001"]),
        Finding(text="Medium theft rate for the SW1A area.", source_ids=["loc-SW1A"]),
    ]


def test_enrichment_agent_returns_data_gaps_from_reply(trace: StageTrace) -> None:
    client = FakeClient(ENRICHMENT_REPLY)

    output = enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    assert output.data_gaps == ["policy.annual_mileage was not given"]


def test_enrichment_agent_sends_every_looked_up_record_id(trace: StageTrace) -> None:
    client = FakeClient(ENRICHMENT_REPLY)

    enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    sent_ids = {r["record_id"] for r in client.sent()["records"]}
    assert sent_ids == set(PRIYA_RECORD_IDS.values())


def test_enrichment_agent_all_providers_found_sends_no_providers_without_data(
    trace: StageTrace,
) -> None:
    client = FakeClient(ENRICHMENT_REPLY)

    enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    assert client.sent()["providers_without_data"] == []


def test_enrichment_agent_sends_its_system_prompt(trace: StageTrace) -> None:
    client = FakeClient(ENRICHMENT_REPLY)

    enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    assert client.calls[0]["system"] == SYSTEM_PROMPT
    assert client.calls[0]["system"].startswith("You are the enrichment step")


def test_enrichment_agent_max_tokens_leaves_room_for_its_output_budget(trace: StageTrace) -> None:
    # A cap under the docs/DESIGN.md budget would cut a normal reply short.
    client = FakeClient(ENRICHMENT_REPLY)

    enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace)

    assert client.calls[0]["max_tokens"] >= BUDGET["enrichment"].output_tokens


def test_enrichment_agent_unknown_applicant_returns_no_records(trace: StageTrace) -> None:
    client = FakeClient(NO_RECORDS_REPLY)

    output = enrichment_agent(EnrichmentInput(intake=NOBODY), client, trace)

    assert output.records == []


def test_enrichment_agent_unknown_applicant_returns_no_findings(trace: StageTrace) -> None:
    client = FakeClient(NO_RECORDS_REPLY)

    output = enrichment_agent(EnrichmentInput(intake=NOBODY), client, trace)

    assert output.findings == []


def test_enrichment_agent_unknown_applicant_sends_no_records(trace: StageTrace) -> None:
    client = FakeClient(NO_RECORDS_REPLY)

    enrichment_agent(EnrichmentInput(intake=NOBODY), client, trace)

    assert client.sent()["records"] == []


def test_enrichment_agent_unknown_applicant_names_every_provider_without_data(
    trace: StageTrace,
) -> None:
    client = FakeClient(NO_RECORDS_REPLY)

    enrichment_agent(EnrichmentInput(intake=NOBODY), client, trace)

    assert client.sent()["providers_without_data"] == ALL_PROVIDERS


@pytest.mark.parametrize("reply", INVALID_REPLIES, ids=INVALID_REPLY_IDS)
def test_enrichment_agent_three_invalid_replies_raises_agent_failure(
    trace: StageTrace, reply: str, backoff_waits: list[float]
) -> None:
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure):
        enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace, sleep=backoff_waits.append)


@pytest.mark.parametrize("reply", INVALID_REPLIES, ids=INVALID_REPLY_IDS)
def test_enrichment_agent_three_invalid_replies_traces_each_as_invalid_output(
    trace: StageTrace, reply: str, backoff_waits: list[float]
) -> None:
    client = FakeClient(reply, reply, reply)

    with pytest.raises(AgentFailure):  # the raise is covered by the test above
        enrichment_agent(EnrichmentInput(intake=PRIYA), client, trace, sleep=backoff_waits.append)

    assert [entry.status for entry in read_trace(trace.path)] == ["invalid_output"] * 3


# ---------- real model (slow) ----------


@pytest.mark.slow
@pytest.mark.eval
def test_real_enrichment_agent_priya_returns_at_least_one_finding(
    real_enrichment_output: EnrichmentOutput,
) -> None:
    assert len(real_enrichment_output.findings) >= 1


@pytest.mark.slow
@pytest.mark.eval
def test_real_enrichment_agent_priya_reports_mileage_as_data_gap(
    real_enrichment_output: EnrichmentOutput,
) -> None:
    assert any("mileage" in gap for gap in real_enrichment_output.data_gaps)
