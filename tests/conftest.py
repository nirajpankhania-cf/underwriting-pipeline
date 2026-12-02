"""Shared data, fakes, helpers and fixtures for the whole test suite.

Data. One applicant, Priya Shah, runs through every fast test. APPLICATION is her raw
application, INTAKE_REPLY the canned intake answer and PRIYA the IntakeOutput it parses to.
ENRICHMENT_REPLY, RISK_REPLY and RECOMMENDATION_REPLY are the canned answers of the later
agents for her, and EXPECTED_RISK is what RISK_REPLY parses to. The intake reply reports
policy.annual_mileage as missing, so the recommendation agent's own guardrail turns the canned
"approve" into "refer" whenever the four replies run through the pipeline. Test files import
these by name and keep file-local data at their own top.

Fakes. FakeClient stands in for AnthropicFoundry: each scripted reply, text or exception, is
used once in order, and every create() call is recorded in `calls`. timeout() and
connection_error() build the SDK's own exception types.

Pipeline helpers. run_pipeline runs one case through run_case with a fake client and captures
the structlog events. read_entries and read_case read back what the run wrote to disk, and
named filters captured events by name.

Fixtures. `trace` writes to a throwaway file. `backoff_waits` collects the waits a test passes
as `sleep=backoff_waits.append`, so nothing sleeps. `fake_model_name` names the model and
clears CI for tests that use a fake client; real-model tests must not request it.

Real-model tests. load_dotenv runs here so the eval skip rule can see the key in .env. Plain
`pytest` deselects slow tests (pyproject addopts); `pytest -m slow` runs them, and every eval
test skips when ANTHROPIC_FOUNDRY_API_KEY is not set.
"""

import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import APIConnectionError, APITimeoutError
from anthropic.types import Message, TextBlock, Usage
from dotenv import load_dotenv
from structlog.contextvars import merge_contextvars
from structlog.testing import capture_logs
from structlog.typing import EventDict

from underwriting.llm import Sleep
from underwriting.pipeline import run_case
from underwriting.state import (
    Applicant,
    CaseRecord,
    IntakeOutput,
    PolicyRequest,
    RiskFactor,
    RiskOutput,
    Vehicle,
)
from underwriting.tracing import StageTrace

load_dotenv()

CASE_ID = "case-001"

APPLICATION = {
    "applicant": {
        "name": "Priya Shah",
        "dob": "1988-03-14",
        "years_licensed": 12,
        "postcode": "SW1A 1AA",
    },
    "vehicle": {"make": "Toyota", "model": "Corolla", "year": 2020, "value_gbp": 14500},
    "cover": "comprehensive",
}

INTAKE_REPLY = """{
  "applicant": {"full_name": "Priya Shah", "date_of_birth": "1988-03-14",
                "licence_years": 12, "postcode": "SW1A 1AA"},
  "vehicle": {"make": "Toyota", "model": "Corolla", "year": 2020, "estimated_value": 14500},
  "policy": {"coverage": "comprehensive", "annual_mileage": null},
  "missing_fields": ["policy.annual_mileage"]
}"""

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

# What the enrichment fixture holds for Priya, by provider.
PRIYA_RECORD_IDS = {
    "claims_history": "claims-001",
    "credit_band": "credit-001",
    "location_hazard": "loc-SW1A",
}

ENRICHMENT_REPLY = """{
  "findings": [
    {"text": "No claims in the last five years.", "source_ids": ["claims-001"]},
    {"text": "Medium theft rate for the SW1A area.", "source_ids": ["loc-SW1A"]}
  ],
  "data_gaps": ["policy.annual_mileage was not given"]
}"""

RISK_REPLY = """{
  "factors": [
    {"name": "claims_history", "score": 10, "note": "No claims in five years."},
    {"name": "credit_band", "score": 30, "note": "Band B is a good credit band."},
    {"name": "location_hazard", "score": 45, "note": "Medium theft rate, low flood risk."}
  ],
  "overall_score": 25,
  "rationale": "Clean record and good credit; annual mileage is missing."
}"""

EXPECTED_RISK = RiskOutput(
    factors=[
        RiskFactor(name="claims_history", score=10, note="No claims in five years."),
        RiskFactor(name="credit_band", score=30, note="Band B is a good credit band."),
        RiskFactor(name="location_hazard", score=45, note="Medium theft rate, low flood risk."),
    ],
    overall_score=25,
    rationale="Clean record and good credit; annual mileage is missing.",
)

RECOMMENDATION_REPLY = """{
  "decision": "approve",
  "reasons": ["No claims in five years.", "The overall risk score of 25 is low."],
  "conditions": ["Vehicle kept in a locked garage overnight."]
}"""

# One canned reply per stage, in pipeline order.
REPLIES = (INTAKE_REPLY, ENRICHMENT_REPLY, RISK_REPLY, RECOMMENDATION_REPLY)


def timeout() -> APITimeoutError:
    """What the SDK raises when a call exceeds its timeout."""
    return APITimeoutError(request=httpx2.Request("POST", "https://fake.invalid/v1/messages"))


def connection_error() -> APIConnectionError:
    """What the SDK raises when the connection drops."""
    return APIConnectionError(request=httpx2.Request("POST", "https://fake.invalid/v1/messages"))


class FakeMessages:
    """Mirrors client.messages: records each create() call, then replies or raises as scripted."""

    def __init__(
        self, calls: list[dict[str, Any]], replies: list[str | Exception], usage: Usage
    ) -> None:
        self.calls = calls
        self.replies = replies
        self.usage = usage

    def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        if not self.replies:
            raise AssertionError(f"no canned reply left for call {len(self.calls)}")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Message(
            id="msg_fake",
            type="message",
            role="assistant",
            model=str(kwargs["model"]),
            content=[TextBlock(type="text", text=reply)],
            stop_reason="end_turn",
            stop_sequence=None,
            usage=self.usage,
        )


class FakeClient:
    """Replaces AnthropicFoundry in tests. Each reply (text or exception) is used once, in order."""

    def __init__(
        self, *replies: str | Exception, input_tokens: int = 10, output_tokens: int = 20
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens)
        self.messages = FakeMessages(self.calls, list(replies), usage)


def make_trace(path: Path) -> StageTrace:
    """A stage trace for a single agent call outside the pipeline, written to `path`."""
    return StageTrace(
        path=path,
        case_id="case-test",
        trace_id="trace-test",
        step="test",
        agent="test_agent",
        input_source=["raw_application"],
        state_writes="test",
        env="local-fake",
    )


def run_pipeline(
    tmp_path: Path, client: FakeClient, sleep: Sleep
) -> tuple[CaseRecord, list[EventDict]]:
    """Run Priya's application through run_case and return the record and the log events."""
    with capture_logs(processors=[merge_contextvars]) as events:
        record = run_case(
            CASE_ID,
            APPLICATION,
            client,
            cases_dir=tmp_path / "cases",
            traces_dir=tmp_path / "traces",
            sleep=sleep,
        )
    return record, events


def read_entries(tmp_path: Path, step: str | None = None) -> list[dict[str, Any]]:
    """The trace entries run_pipeline wrote, as raw JSON objects, optionally for one step."""
    lines = (tmp_path / "traces" / f"{CASE_ID}.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines]
    return [entry for entry in entries if step is None or entry["step"] == step]


def read_case(tmp_path: Path) -> CaseRecord:
    """The saved case record, re-validated, so a saved record that breaks a guardrail fails."""
    return CaseRecord.model_validate_json((tmp_path / "cases" / f"{CASE_ID}.json").read_text())


def named(events: list[EventDict], name: str) -> list[EventDict]:
    return [event for event in events if event["event"] == name]


@pytest.fixture
def trace(tmp_path: Path) -> StageTrace:
    return make_trace(tmp_path / "trace.jsonl")


@pytest.fixture
def backoff_waits() -> list[float]:
    return []


@pytest.fixture
def fake_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNDERWRITING_MODEL", "test-model")
    monkeypatch.delenv("CI", raising=False)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if os.environ.get("ANTHROPIC_FOUNDRY_API_KEY"):
        return
    skip = pytest.mark.skip(reason="ANTHROPIC_FOUNDRY_API_KEY is not set")
    for item in items:
        if "eval" in item.keywords:
            item.add_marker(skip)
