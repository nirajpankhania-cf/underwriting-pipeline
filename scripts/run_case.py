"""Run one mock application live through Foundry and print its trace.

Usage: python scripts/run_case.py --case low-risk   (ids are in fixtures/applications.json)
"""

import argparse
from pathlib import Path

from anthropic import AnthropicFoundry
from dotenv import load_dotenv

from underwriting.cases import load_cases
from underwriting.logging_setup import configure_logging
from underwriting.pipeline import run_case
from underwriting.tracing import print_trace


def main() -> None:
    cases = load_cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=sorted(cases), dest="case_id")
    parser.add_argument("--cases-dir", type=Path, default=Path("cases"))
    parser.add_argument("--traces-dir", type=Path, default=Path("traces"))
    args = parser.parse_args()

    load_dotenv()
    configure_logging()
    trace_path = args.traces_dir / f"{args.case_id}.jsonl"
    if trace_path.exists():
        trace_path.unlink()  # a rerun must not append to the last run's attempts
        print(f"removed the previous trace {trace_path}")

    case = cases[args.case_id]
    record = run_case(
        args.case_id,
        case.application,
        AnthropicFoundry(max_retries=0),
        cases_dir=args.cases_dir,
        traces_dir=args.traces_dir,
    )
    print_trace(trace_path)
    print(f"decision={record.decision} expected={case.expected_decision}")


if __name__ == "__main__":
    main()
