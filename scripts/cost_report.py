"""Print tokens, cost and latency per agent and per case from trace files, next to the budget.

Usage: python scripts/cost_report.py [trace.jsonl or directory ...]   (default: traces/)
"""

import argparse
import sys
from pathlib import Path

from underwriting.cost_report import load_summaries, print_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("traces")])
    args = parser.parse_args(argv)
    files = [f for p in args.paths for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]
    if not files:
        parser.error("no trace files found")
    try:
        summaries = load_summaries(files)
    except ValueError as exc:  # an empty trace file or a line cut short
        sys.exit(f"cost_report: {exc}")
    print_report(summaries)


if __name__ == "__main__":
    main()
