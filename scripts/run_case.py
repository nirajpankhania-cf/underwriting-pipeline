"""Run one mock application live through Foundry and print its trace.

Usage: python scripts/run_case.py --case low-risk   (ids are in fixtures/applications.json)
       python scripts/run_case.py --case low-risk --inject-timeout risk_scoring

With --inject-timeout, every model call made by that one agent times out before it leaves the
machine, so the terminal shows the retries, the backoff and the escalation. The other agents
run live as normal.
"""

import argparse
from pathlib import Path
from typing import Any

import httpx2
from anthropic import APITimeoutError
from anthropic.resources.messages import Messages
from anthropic.types import Message
from dotenv import load_dotenv

from underwriting.agents import enrichment, intake, recommendation, risk_scoring
from underwriting.cases import load_cases
from underwriting.foundry import FoundryAdapter
from underwriting.logging_setup import configure_logging
from underwriting.pipeline import run_case
from underwriting.state import STAGES, Stage
from underwriting.tracing import print_trace

# A call is recognised as one agent's by its system prompt; that is the only thing the
# client sees that differs between agents.
SYSTEM_PROMPTS: dict[Stage, str] = {
    "intake": intake.SYSTEM_PROMPT,
    "enrichment": enrichment.SYSTEM_PROMPT,
    "risk_scoring": risk_scoring.SYSTEM_PROMPT,
    "recommendation": recommendation.SYSTEM_PROMPT,
}


class TimeoutInjector:
    """Stands in for client.messages: one agent's calls time out, the rest go to Foundry."""

    def __init__(self, messages: Messages, system: str) -> None:
        self.messages = messages
        self.system = system

    def create(self, **kwargs: Any) -> Message:
        if kwargs["system"] == self.system:
            raise APITimeoutError(request=httpx2.Request("POST", "https://injected.invalid"))
        return self.messages.create(**kwargs)


def main() -> None:
    cases = load_cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(cases), dest="case_id")
    parser.add_argument("--inject-timeout", choices=STAGES, metavar="AGENT", dest="inject")
    parser.add_argument("--cases-dir", type=Path, default=Path("cases"))
    parser.add_argument("--traces-dir", type=Path, default=Path("traces"))
    args = parser.parse_args()

    load_dotenv()
    configure_logging()
    trace_path = args.traces_dir / f"{args.case_id}.jsonl"
    if trace_path.exists():
        trace_path.unlink()  # a rerun must not append to the last run's attempts
        print(f"removed the previous trace {trace_path}")

    client = FoundryAdapter()
    if args.inject:
        # messages is a cached_property on the SDK client, so setting it on this instance
        # replaces it for this run only. The client is still the real AnthropicFoundry.
        client.sdk.messages = TimeoutInjector(  # pyright: ignore[reportAttributeAccessIssue]
            client.sdk.messages, SYSTEM_PROMPTS[args.inject]
        )

    case = cases[args.case_id]
    record = run_case(
        args.case_id,
        case.application,
        client,
        cases_dir=args.cases_dir,
        traces_dir=args.traces_dir,
    )
    print_trace(trace_path)
    print(f"status={record.status} decision={record.decision} expected={case.expected_decision}")
    if record.escalation is not None:
        print(f"escalation={record.escalation.model_dump_json()}")
        print(f"stage_status={record.stage_status}")


if __name__ == "__main__":
    main()
