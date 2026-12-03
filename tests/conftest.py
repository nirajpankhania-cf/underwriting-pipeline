"""Shared data, fakes, helpers and fixtures for the whole test suite.

Data. One applicant, Priya Shah, runs through every fast test. APPLICATION is her raw
application, INTAKE_REPLY the canned intake answer and PRIYA the IntakeOutput it parses to.
ENRICHMENT_REPLY, RISK_REPLY and RECOMMENDATION_REPLY are the canned answers of the later
agents for her, and EXPECTED_RISK is what RISK_REPLY parses to. The intake reply reports
policy.annual_mileage as missing, so the decision rule turns the canned "approve" into "refer"
whenever REPLIES runs through the pipeline. COMPLETE_REPLIES is the same case with the mileage
given and no data gaps, which the pipeline approves; COMPLETE_PRIYA is its parsed intake. Test
files import these by name and keep file-local data at their own top.

Fakes. FakeClient stands in for FoundryAdapter behind the model port: each scripted reply,
text, Completion or exception, is used once in order, and every complete() call is recorded
in `calls`. A Completion is returned as it is, so a test can set its stop_reason. Its model
is UNDERWRITING_MODEL unless `model=` names another, as a fallback fake does.
timeout(), connection_error() and rejected() build the port's three failures.

Pipeline helpers. run_pipeline runs one case through run_case with a fake client and captures
the structlog events. read_entries and read_case read back what the run wrote to disk, and
named filters captured events by name.

Fixtures. `trace` writes to a throwaway file. `backoff_waits` collects the waits a test passes
as `sleep=backoff_waits.append`, so nothing sleeps. `fake_model_name` names the model and
clears CI for tests that use a fake client; real-model tests must not request it.

Isolation. Every fast test runs with no network and none of the real keys: an autouse fixture
removes the model, fallback and CI variables from the environment and makes any socket
connection or name lookup raise NetworkBlocked. Slow tests are left alone.

Real-model tests. Plain `pytest` deselects slow tests (pyproject addopts); `pytest -m slow`
runs them, and only then is .env loaded, so the eval skip rule can see the keys. An eval test
marked fallback skips when FALLBACK_API_KEY is not set, and every other eval test skips when
ANTHROPIC_FOUNDRY_API_KEY is not set.
"""

import json
import os
import socket
from datetime import date
from pathlib import Path
from typing import Any, NoReturn

import pytest
from dotenv import load_dotenv
from structlog.contextvars import merge_contextvars
from structlog.testing import capture_logs
from structlog.typing import EventDict

from underwriting.llm import (
    Completion,
    LLMClient,
    ModelRejected,
    ModelTimeout,
    ModelUnavailable,
    Sleep,
)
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

# The same case with nothing missing: the canned approve on a score of 25 stands.
COMPLETE_INTAKE_REPLY = INTAKE_REPLY.replace('"annual_mileage": null', '"annual_mileage": 8000')
COMPLETE_INTAKE_REPLY = COMPLETE_INTAKE_REPLY.replace('["policy.annual_mileage"]', "[]")
GAPLESS_ENRICHMENT_REPLY = ENRICHMENT_REPLY.replace('["policy.annual_mileage was not given"]', "[]")
COMPLETE_REPLIES = (
    COMPLETE_INTAKE_REPLY,
    GAPLESS_ENRICHMENT_REPLY,
    RISK_REPLY,
    RECOMMENDATION_REPLY,
)
COMPLETE_PRIYA = IntakeOutput(
    applicant=PRIYA.applicant,
    vehicle=PRIYA.vehicle,
    policy=PolicyRequest(coverage="comprehensive", annual_mileage=8000),
    missing_fields=[],
)


def timeout() -> ModelTimeout:
    """What an adapter raises when a call exceeds its timeout."""
    return ModelTimeout("Request timed out.")


def connection_error() -> ModelUnavailable:
    """What an adapter raises when the connection drops."""
    return ModelUnavailable("Connection error.")


def rejected() -> ModelRejected:
    """What an adapter raises when the host refuses the request, such as for an expired key."""
    return ModelRejected("Error code: 401 - invalid api key")


class FakeClient:
    """Replaces FoundryAdapter in tests. Each reply is used once, in order."""

    live = False

    def __init__(
        self,
        *replies: str | Completion | Exception,
        input_tokens: int = 10,
        output_tokens: int = 20,
        model: str | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.replies = list(replies)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.model_name = model

    @property
    def model(self) -> str:
        # Read when asked, as FoundryAdapter does: a test may set it after building the client.
        return self.model_name or os.environ["UNDERWRITING_MODEL"]

    def complete(self, *, system: str, user: str, max_tokens: int, timeout: float) -> Completion:
        self.calls.append(
            {"system": system, "user": user, "max_tokens": max_tokens, "timeout": timeout}
        )
        if not self.replies:
            raise AssertionError(f"no canned reply left for call {len(self.calls)}")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, Completion):
            return reply
        return Completion(reply, self.input_tokens, self.output_tokens, self.model)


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
    tmp_path: Path,
    client: LLMClient,
    sleep: Sleep,
    *,
    application: dict[str, Any] = APPLICATION,
    overwrite: bool = False,
) -> tuple[CaseRecord, list[EventDict]]:
    """Run an application, Priya's by default, through run_case; return the record and events."""
    with capture_logs(processors=[merge_contextvars]) as events:
        record = run_case(
            CASE_ID,
            application,
            client,
            cases_dir=tmp_path / "cases",
            traces_dir=tmp_path / "traces",
            sleep=sleep,
            overwrite=overwrite,
        )
    return record, events


def read_entries(tmp_path: Path, step: str | None = None) -> list[dict[str, Any]]:
    """The trace entries run_pipeline wrote, as raw JSON objects, optionally for one step."""
    lines = (tmp_path / "traces" / f"{CASE_ID}.jsonl").read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines]
    return [entry for entry in entries if step is None or entry["step"] == step]


def read_case(tmp_path: Path) -> CaseRecord:
    """The saved case record, re-validated, so a saved record that breaks a guardrail fails."""
    text = (tmp_path / "cases" / f"{CASE_ID}.json").read_text(encoding="utf-8")
    return CaseRecord.model_validate_json(text)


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


# Variables a fast test must not see: real keys and endpoints, the model and fallback settings.
ISOLATED_PREFIXES = ("ANTHROPIC_", "OPENAI_", "FALLBACK_", "UNDERWRITING_")


class NetworkBlocked(Exception):
    """A fast test tried to reach the network."""


def _no_network(*args: object, **kwargs: object) -> NoReturn:
    raise NetworkBlocked("a fast test may not use the network; a real call is a slow test")


@pytest.fixture(autouse=True)
def fast_test_isolation(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("slow"):
        return
    for name in [name for name in os.environ if name.startswith(ISOLATED_PREFIXES)]:
        monkeypatch.delenv(name)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)


@pytest.hookimpl(trylast=True)  # after -m has deselected, so `items` is what will run
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if any(item.get_closest_marker("slow") for item in items):
        load_dotenv()
    for item in items:
        key = "FALLBACK_API_KEY" if "fallback" in item.keywords else "ANTHROPIC_FOUNDRY_API_KEY"
        if "eval" in item.keywords and not os.environ.get(key):
            item.add_marker(pytest.mark.skip(reason=f"{key} is not set"))
