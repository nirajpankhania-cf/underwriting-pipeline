"""Tokens, cost and latency per agent and per case, read from trace files, next to the budget."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from underwriting.costs import BUDGET, CASE_BUDGET, PRICES_AS_OF, USD_PER_MTOK, Budget
from underwriting.state import STAGES, Stage
from underwriting.tracing import TraceEntry, read_trace


@dataclass(frozen=True)
class Totals:
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float | None
    attempts: int


@dataclass(frozen=True)
class CaseSummary:
    case_id: str
    models: tuple[str, ...]  # in order of first use: the primary, then any fallback
    env: str
    stages: dict[Stage, Totals]  # the successful attempt of each stage (docs/DESIGN.md budget)
    total: Totals  # every attempt, failed ones included, because they are billed too
    earlier_runs: int = 0  # runs before this one in the same trace file, not counted


def _totals(entries: list[TraceEntry]) -> Totals:
    priced = [e.cost_usd for e in entries if e.cost_usd is not None]
    return Totals(
        input_tokens=sum(e.input_tokens for e in entries),
        output_tokens=sum(e.output_tokens for e in entries),
        latency_ms=sum(e.duration_ms for e in entries),
        cost_usd=sum(priced) if priced else None,
        attempts=len(entries),
    )


def summarise(entries: list[TraceEntry]) -> CaseSummary:
    """One case's trace entries, grouped by stage in pipeline order."""
    stages: dict[Stage, Totals] = {}
    for stage in STAGES:
        attempts = [e for e in entries if e.step == stage]
        if attempts:
            successful = [e for e in attempts if e.status == "ok"] or attempts[-1:]
            stages[stage] = replace(_totals(successful), attempts=len(attempts))
    first = entries[0]
    models = tuple(dict.fromkeys(e.model for e in entries))
    return CaseSummary(first.case_id, models, first.env, stages, _totals(entries))


def mean_per_stage(summaries: list[CaseSummary]) -> dict[Stage, Totals]:
    """Average of each stage across the cases that ran it. Fills the DESIGN.md actual columns."""
    means: dict[Stage, Totals] = {}
    for stage in STAGES:
        runs = [s.stages[stage] for s in summaries if stage in s.stages]
        if runs:
            priced = [r.cost_usd for r in runs if r.cost_usd is not None]
            means[stage] = Totals(
                input_tokens=round(sum(r.input_tokens for r in runs) / len(runs)),
                output_tokens=round(sum(r.output_tokens for r in runs) / len(runs)),
                latency_ms=round(sum(r.latency_ms for r in runs) / len(runs)),
                cost_usd=sum(priced) / len(priced) if priced else None,
                attempts=round(sum(r.attempts for r in runs) / len(runs)),
            )
    return means


def load_summaries(paths: Iterable[Path]) -> list[CaseSummary]:
    """One summary per trace file. A file with no entries raises ValueError."""
    return [_summarise_file(path) for path in sorted(paths)]


def _summarise_file(path: Path) -> CaseSummary:
    """The last run in the file, grouped by trace_id. The case file on disk is that run's."""
    runs: dict[str, list[TraceEntry]] = {}
    for entry in read_trace(path):
        runs.setdefault(entry.trace_id, []).append(entry)
    if not runs:
        raise ValueError(f"{path}: no trace entries")
    *earlier, last = runs.values()
    return replace(summarise(last), earlier_runs=len(earlier))


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _seconds(ms: int) -> str:
    return f"{ms / 1000:.1f}s"


def _cell(actual: int, budget: int, fmt: Callable[[int], str], width: int) -> str:
    return f"{fmt(actual)}{'!' if actual > budget else ' '} ({fmt(budget)})".ljust(width)


def _row(name: str, totals: Totals, budget: Budget, model: str) -> str:
    cost, budget_cost = totals.cost_usd, budget.cost_usd(model)
    over_cost = cost is not None and budget_cost is not None and cost > budget_cost
    cells = [
        name.ljust(15),
        _cell(totals.input_tokens, budget.input_tokens, str, 14),
        _cell(totals.output_tokens, budget.output_tokens, str, 14),
        _cell(totals.latency_ms, budget.latency_ms, _seconds, 18),
        f"{_money(cost)}{'!' if over_cost else ' '} ({_money(budget_cost)})".ljust(22),
        str(totals.attempts).rjust(8),
    ]
    return "".join(cells)


HEADER = "".join(
    [
        "agent".ljust(15),
        "in (budget)".ljust(14),
        "out (budget)".ljust(14),
        "latency (budget)".ljust(18),
        "cost (budget)".ljust(22),
        "attempts".rjust(8),
    ]
)


def print_report(summaries: list[CaseSummary], out: Callable[[str], None] = print) -> None:
    """Per case, then the mean per agent across cases. A ! marks a value over its budget."""
    for model in sorted({model for s in summaries for model in s.models}):
        price = USD_PER_MTOK.get(model)
        rate = (
            "no price"
            if price is None
            else f"in ${price.input_usd:.2f} / out ${price.output_usd:.2f}"
        )
        out(f"prices as of {PRICES_AS_OF} (USD per million tokens): {model}: {rate}")
    for summary in summaries:
        _print_case(summary, out)
    if len(summaries) > 1:
        model = summaries[0].models[0]
        out("")
        out(f"mean per agent across {len(summaries)} cases (successful attempt only)")
        out(HEADER)
        for stage, totals in mean_per_stage(summaries).items():
            out(_row(stage, totals, BUDGET[stage], model))


def _print_case(summary: CaseSummary, out: Callable[[str], None]) -> None:
    out("")
    out(f"case {summary.case_id}  model={','.join(summary.models)}  env={summary.env}")
    if summary.earlier_runs:
        runs = "run" if summary.earlier_runs == 1 else "runs"
        out(f"not counted: {summary.earlier_runs} earlier {runs} in the same trace file")
    out(HEADER)
    primary = summary.models[0]  # the budget is priced for the primary model
    for stage, totals in summary.stages.items():
        out(_row(stage, totals, BUDGET[stage], primary))
    out(_row("case total", summary.total, CASE_BUDGET, primary))
