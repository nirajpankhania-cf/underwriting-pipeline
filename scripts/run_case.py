"""Run one mock application live through Foundry and print its trace.

Usage: python scripts/run_case.py --case low-risk   (ids are in fixtures/applications.json)
       python scripts/run_case.py --case low-risk --inject-timeout risk_scoring

The first line printed says whether the fallback model is on, and which model it is.

With --inject-timeout, every model call made by that one agent times out before it leaves the
machine, so the terminal shows the retries, the backoff and the escalation. The other agents
run live as normal.

With UNDERWRITING_FALLBACK=1 in the environment, the model named by FALLBACK_BASE_URL and
FALLBACK_MODEL gets three attempts of its own before a stage escalates. Injected timeouts hit
only the primary, so --inject-timeout shows the fallback answering. A recommended approve is
then referred, because an approve may not rest on a fallback answer.

A rerun of a case replaces its case file and starts its trace afresh.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from underwriting.agents import enrichment, intake, recommendation, risk_scoring
from underwriting.cases import load_cases
from underwriting.foundry import FoundryAdapter
from underwriting.llm import (
    Completion,
    FallbackClient,
    ModelClient,
    ModelTimeout,
    Sleep,
    with_fallback,
)
from underwriting.logging_setup import configure_logging
from underwriting.openai_compat import OpenAICompatAdapter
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


@dataclass(frozen=True)
class TimeoutInjector:
    """Wraps a model client: one agent's calls time out, the rest go through."""

    inner: ModelClient
    system: str

    @property
    def model(self) -> str:
        return self.inner.model

    @property
    def live(self) -> bool:
        return self.inner.live

    def complete(self, *, system: str, user: str, max_tokens: int, timeout: float) -> Completion:
        if system == self.system:
            raise ModelTimeout("Request timed out (injected by --inject-timeout).")
        return self.inner.complete(system=system, user=user, max_tokens=max_tokens, timeout=timeout)


def main(
    argv: list[str] | None = None,
    *,
    primary: ModelClient | None = None,
    sleep: Sleep = time.sleep,
) -> None:
    """Run the case named in argv (default sys.argv) on Foundry, or on `primary` if given."""
    cases = load_cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(cases), dest="case_id")
    parser.add_argument("--inject-timeout", choices=STAGES, metavar="AGENT", dest="inject")
    parser.add_argument("--cases-dir", type=Path, default=Path("cases"))
    parser.add_argument("--traces-dir", type=Path, default=Path("traces"))
    args = parser.parse_args(argv)

    if primary is None:  # .env configures the live model; a caller's own client needs neither
        load_dotenv()
        primary = FoundryAdapter()
    configure_logging()
    trace_path = args.traces_dir / f"{args.case_id}.jsonl"
    rerun = trace_path.exists()  # run_case removes it: a rerun never appends to the last run

    if args.inject:
        primary = TimeoutInjector(primary, SYSTEM_PROMPTS[args.inject])
    client = with_fallback(primary, OpenAICompatAdapter)
    # First line of the output, so a screenshot of the failure demo shows which path ran.
    if isinstance(client, FallbackClient):
        print(f"fallback: on ({client.fallback.model})")
    else:
        print("fallback: off")

    case = cases[args.case_id]
    record = run_case(
        args.case_id,
        case.application,
        client,
        cases_dir=args.cases_dir,
        traces_dir=args.traces_dir,
        sleep=sleep,
        overwrite=True,
    )
    if rerun:
        print(f"removed the previous trace {trace_path}")
    print_trace(trace_path)
    print(f"status={record.status} decision={record.decision} expected={case.expected_decision}")
    if record.decision_overrides:
        print(f"decision_overrides={record.decision_overrides}")
    if record.fallback_stages:
        print(f"fallback_stages={record.fallback_stages}")
    if record.escalation is not None:
        print(f"escalation={record.escalation.model_dump_json()}")
        print(f"stage_status={record.stage_status}")


if __name__ == "__main__":
    main()
