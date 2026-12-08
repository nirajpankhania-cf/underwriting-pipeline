"""Shared data, fakes, helpers and fixtures for the whole test suite.

Test files import what they need from here by name and keep file-local data at their own
top; they never import from each other. The sections below, in order:

Priya's case. One applicant, Priya Shah, runs through every fast test. APPLICATION is her raw
application, INTAKE_REPLY the canned intake answer and PRIYA the IntakeOutput it parses to.
ENRICHMENT_REPLY, RISK_REPLY and RECOMMENDATION_REPLY are the canned answers of the later
agents for her, and EXPECTED_RISK is what RISK_REPLY parses to. The intake reply reports
policy.annual_mileage as missing, so the decision rule turns the canned "approve" into "refer"
whenever REPLIES runs through the pipeline. COMPLETE_REPLIES is the same case with the mileage
given and no data gaps, which the pipeline approves; COMPLETE_APPLICATION is the form that gives
that mileage, and COMPLETE_PRIYA the parsed intake.

Failures. timeout(), connection_error() and rejected() build the port's three failures.
RISK_RETRIED and RISK_FAILED script COMPLETE_REPLIES with risk scoring timing out once, or
three times so the case escalates.

The fake model client. FakeClient stands in for an adapter behind the model port: each
scripted reply, text, Completion or exception, is used once in order, and a call with no reply
left raises, so a test never has to count calls to know none was extra. Every complete() call
is recorded in `calls`, and sent() reads back the JSON user message of one of them.

call_llm. Answer is a small output model, ANSWER_REPLY a reply that fits it and ANSWER what it
parses to; ask() makes one call_llm call for it. make_trace builds a stage trace outside the
pipeline.

Model adapters. Each real adapter is built over an SDK whose HTTP goes to a handler in the
test, never to a socket: foundry_adapter() and openai_compat_adapter() take a handler, and
answering(), timing_out, refusing_connection and failing_with() build the handlers.

Scripts. load_script loads scripts/<name>.py as a module, so a test can call its main() with
argv, as a user runs it.

The pipeline. run_pipeline runs one case through run_case with a fake client and captures the
structlog events; run_complete does so for COMPLETE_APPLICATION. read_entries and read_case
read back what the run wrote to disk; named and event_names filter the captured events, so a
test can tolerate events it does not name.

Fixtures. `trace` writes to a throwaway file. `backoff_waits` collects the waits a test passes
as `sleep=backoff_waits.append`, so nothing sleeps. fast_test_isolation runs for every fast
test: it removes every ANTHROPIC_, OPENAI_, FALLBACK_ and UNDERWRITING_ variable and CI from
the environment, names the fake models (TEST_MODEL, FALLBACK_TEST_MODEL), and makes any socket
connection or name lookup raise NetworkBlocked; afterwards it resets structlog, which a test
of configure_logging or of a script changes for the whole process. Slow tests are left alone.

Collection. Plain `pytest` deselects slow tests (pyproject addopts); `pytest -m slow` runs
them, and only then is .env loaded, so the eval skip rule can see the keys. An eval test skips,
naming what is missing, unless every variable its model needs is set: FALLBACK_VARIABLES for
one marked fallback, FOUNDRY_VARIABLES for the rest.
"""

import importlib.util
import json
import os
import socket
from collections.abc import Callable, Iterable, Iterator
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import httpx2
import pytest
import structlog
from anthropic import AnthropicFoundry
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from structlog.contextvars import merge_contextvars
from structlog.testing import capture_logs
from structlog.typing import EventDict

from underwriting.foundry import FoundryAdapter
from underwriting.llm import (
    Completion,
    LLMClient,
    ModelClient,
    ModelRejected,
    ModelTimeout,
    ModelUnavailable,
    Sleep,
    call_llm,
)
from underwriting.openai_compat import OpenAICompatAdapter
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
from underwriting.tracing import Env, StageTrace

# ---------- Priya's case ----------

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
COMPLETE_APPLICATION = APPLICATION | {"annual_mileage": 8000}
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


# ---------- failures ----------


def timeout() -> ModelTimeout:
    """What an adapter raises when a call exceeds its timeout."""
    return ModelTimeout("Request timed out.")


def connection_error() -> ModelUnavailable:
    """What an adapter raises when the connection drops."""
    return ModelUnavailable("Connection error.")


def rejected() -> ModelRejected:
    """What an adapter raises when the host refuses the request, such as for an expired key."""
    return ModelRejected("Error code: 401 - invalid api key")


Replies = tuple[str | Completion | Exception, ...]

# COMPLETE_REPLIES with risk scoring timing out once, then answering; and three times, so the
# case escalates before the recommendation.
RISK_RETRIED: Replies = (*COMPLETE_REPLIES[:2], timeout(), RISK_REPLY, RECOMMENDATION_REPLY)
RISK_FAILED: Replies = (*COMPLETE_REPLIES[:2], timeout(), timeout(), timeout())


# ---------- the fake model client ----------

TEST_MODEL = "test-model"  # UNDERWRITING_MODEL in every fast test
FALLBACK_TEST_MODEL = "fallback-test"  # FALLBACK_MODEL in every fast test


class FakeClient:
    """Replaces an adapter in tests. Each reply is used once, in order."""

    def __init__(
        self,
        *replies: str | Completion | Exception,
        input_tokens: int = 10,
        output_tokens: int = 20,
        model: str | None = None,
        live: bool = False,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.replies = list(replies)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.model_name = model
        self.live = live  # True stands in for a real adapter, whose calls leave the machine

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

    def sent(self, call: int = 0) -> Any:
        """The JSON user message of one call, the first by default."""
        return json.loads(self.calls[call]["user"])


# ---------- call_llm ----------


class Answer(BaseModel):
    verdict: str
    score: int


ANSWER_REPLY = '{"verdict": "approve", "score": 7}'
ANSWER = Answer(verdict="approve", score=7)  # what ANSWER_REPLY parses to


def ask(client: LLMClient, trace: StageTrace, sleep: Sleep) -> Answer:
    """One call_llm call for an Answer, with fixed prompts and limits."""
    return call_llm(
        client,
        system="sys",
        user="usr",
        output_model=Answer,
        max_tokens=64,
        trace=trace,
        prompt_version="answer-v1",
        sleep=sleep,
    ).output


def make_trace(path: Path, env: Env = "local-fake") -> StageTrace:
    """A stage trace for a single agent call outside the pipeline, written to `path`.

    A real-model test passes env=detect_env(client), so its entries are not labelled fake.
    """
    return StageTrace(
        path=path,
        case_id="case-test",
        trace_id="trace-test",
        step="test",
        agent="test_agent",
        input_source=["raw_application"],
        state_writes="test",
        env=env,
    )


# ---------- model adapters ----------

Handler = Callable[[httpx2.Request], httpx2.Response]

# What Foundry returns for "Underwriting" split over two text blocks, 11 tokens in and 5 out.
FOUNDRY_REPLY: dict[str, Any] = {
    "id": "msg_fake",
    "type": "message",
    "role": "assistant",
    "model": TEST_MODEL,
    "content": [{"type": "text", "text": "Under"}, {"type": "text", "text": "writing"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 11, "output_tokens": 5},
}

# What an OpenAI-compatible host returns for "Underwriting", 11 tokens in and 5 out.
OPENAI_REPLY: dict[str, Any] = {
    "id": "chatcmpl-fake",
    "object": "chat.completion",
    "created": 0,
    "model": FALLBACK_TEST_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Underwriting"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
}


def _http(handler: Handler) -> httpx2.Client:
    return httpx2.Client(transport=httpx2.MockTransport(handler))


def foundry_adapter(handler: Handler) -> FoundryAdapter:
    """A FoundryAdapter on the real SDK, whose requests go to `handler`."""
    sdk = AnthropicFoundry(
        api_key="fake", base_url="https://fake.invalid", max_retries=0, http_client=_http(handler)
    )
    return FoundryAdapter(sdk)


def openai_compat_adapter(handler: Handler) -> OpenAICompatAdapter:
    """An OpenAICompatAdapter on the real SDK, whose requests go to `handler`."""
    sdk = OpenAI(
        api_key="fake", base_url="https://fake.invalid", max_retries=0, http_client=_http(handler)
    )
    return OpenAICompatAdapter(sdk)


def complete(adapter: ModelClient) -> Completion:
    """One call with fixed prompts and limits."""
    return adapter.complete(system="sys", user="usr", max_tokens=64, timeout=30.0)


def answering(body: dict[str, Any], sent: list[httpx2.Request] | None = None) -> Handler:
    """A host that answers 200 with `body`, noting each request in `sent` when given."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if sent is not None:
            sent.append(request)
        return httpx2.Response(200, json=body)

    return handler


def timing_out(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("timed out", request=request)


def refusing_connection(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("refused", request=request)


def failing_with(status: int) -> Handler:
    """A host that answers every request with an error status."""
    return lambda request: httpx2.Response(status, json={"error": "refused"})


# ---------- the pipeline ----------

Outcome = tuple[CaseRecord, list[EventDict]]


def run_pipeline(
    tmp_path: Path,
    client: LLMClient,
    sleep: Sleep,
    *,
    application: dict[str, Any] = APPLICATION,
    overwrite: bool = False,
) -> Outcome:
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


def run_complete(tmp_path: Path, client: LLMClient, sleep: Sleep) -> Outcome:
    """Run COMPLETE_APPLICATION, the form the COMPLETE_REPLIES answer, through run_case."""
    return run_pipeline(tmp_path, client, sleep, application=COMPLETE_APPLICATION)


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


def event_names(events: list[EventDict], wanted: Iterable[str]) -> list[str]:
    """The names of the events in `wanted`, in the order logged; any other event is ignored."""
    names = set(wanted)
    return [event["event"] for event in events if event["event"] in names]


# ---------- scripts ----------

ROOT = Path(__file__).parent.parent


def load_script(name: str) -> ModuleType:
    """scripts/<name>.py as a module, so a test can call its main() as a user runs it."""
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    if spec is None or spec.loader is None:
        raise FileNotFoundError(name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- fixtures ----------


@pytest.fixture
def trace(tmp_path: Path) -> StageTrace:
    return make_trace(tmp_path / "trace.jsonl")


@pytest.fixture
def backoff_waits() -> list[float]:
    return []


# Variables a fast test must not see: real keys and endpoints, the model and fallback settings.
ISOLATED_PREFIXES = ("ANTHROPIC_", "OPENAI_", "FALLBACK_", "UNDERWRITING_")


class NetworkBlocked(Exception):
    """A fast test tried to reach the network."""


def _no_network(*args: object, **kwargs: object) -> NoReturn:
    raise NetworkBlocked("a fast test may not use the network; a real call is a slow test")


@pytest.fixture(autouse=True)
def fast_test_isolation(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    if request.node.get_closest_marker("slow"):
        yield
        return
    for name in [name for name in os.environ if name.startswith(ISOLATED_PREFIXES)]:
        monkeypatch.delenv(name)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("UNDERWRITING_MODEL", TEST_MODEL)
    monkeypatch.setenv("FALLBACK_MODEL", FALLBACK_TEST_MODEL)
    # allow: sockets have no seam to pass a fake through, so the guard patches them
    monkeypatch.setattr(socket.socket, "connect", _no_network)  # allow: as above
    monkeypatch.setattr(socket.socket, "connect_ex", _no_network)  # allow: as above
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)  # allow: as above
    yield
    structlog.reset_defaults()  # a test that ran configure_logging changed it for the process


# ---------- collection ----------


# What a real-model test needs set, each entry one variable or a choice of them. The SDK finds
# Foundry by its resource name or by a base URL.
FOUNDRY_VARIABLES = (
    ("ANTHROPIC_FOUNDRY_API_KEY",),
    ("UNDERWRITING_MODEL",),
    ("ANTHROPIC_FOUNDRY_RESOURCE", "ANTHROPIC_FOUNDRY_BASE_URL"),
)
FALLBACK_VARIABLES = (("FALLBACK_API_KEY",), ("FALLBACK_BASE_URL",), ("FALLBACK_MODEL",))


def missing_variables(*, fallback: bool) -> list[str]:
    """The variables a real-model test needs that are not set, so it can skip naming them."""
    needed = FALLBACK_VARIABLES if fallback else FOUNDRY_VARIABLES
    return [" or ".join(names) for names in needed if not any(map(os.environ.get, names))]


@pytest.hookimpl(trylast=True)  # after -m has deselected, so `items` is what will run
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if any(item.get_closest_marker("slow") for item in items):
        load_dotenv()
    for item in items:
        missing = missing_variables(fallback="fallback" in item.keywords)
        if "eval" in item.keywords and missing:
            item.add_marker(pytest.mark.skip(reason=f"not set: {', '.join(missing)}"))
