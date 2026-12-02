"""The cost report sums every attempt per case, budgets the successful attempt per agent."""

from pathlib import Path

import pytest

from underwriting.cost_report import load_summaries, mean_per_stage, print_report, summarise
from underwriting.costs import cost_usd
from underwriting.llm import InvalidOutput
from underwriting.state import STAGES, Stage
from underwriting.tracing import StageTrace, read_trace

MODEL = "claude-fable-5-2"


def write_trace(
    path: Path, case_id: str, model: str, stage_tokens: dict[Stage, tuple[int, int]]
) -> None:
    """One ok entry per stage; the risk scoring stage first fails once with 50/5 tokens."""
    for stage, (input_tokens, output_tokens) in stage_tokens.items():
        trace = StageTrace(path, case_id, "t", stage, f"{stage}_agent", [], stage, "local-fake")
        if stage == "risk_scoring":
            with (
                pytest.raises(InvalidOutput),
                trace.attempt(model=model, prompt_version="v1", input="in", source_ids=[]) as span,
            ):
                span.input_tokens, span.output_tokens, span.status = 50, 5, "invalid_output"
                raise InvalidOutput("not json")
        with trace.attempt(
            model=model, prompt_version="v1", input="in", source_ids=[], attempt=2
        ) as span:
            span.input_tokens, span.output_tokens, span.status = input_tokens, output_tokens, "ok"


TOKENS: dict[Stage, tuple[int, int]] = {
    "intake": (600, 300),
    "enrichment": (800, 400),
    "risk_scoring": (1300, 900),  # over the 1,200 input budget
    "recommendation": (1000, 400),
}


def test_per_agent_uses_the_successful_attempt_and_per_case_counts_every_attempt(
    tmp_path: Path,
) -> None:
    write_trace(tmp_path / "a.jsonl", "case-a", MODEL, TOKENS)

    summary = summarise(read_trace(tmp_path / "a.jsonl"))

    assert (summary.case_id, summary.model, summary.env) == ("case-a", MODEL, "local-fake")
    assert tuple(summary.stages) == STAGES
    risk = summary.stages["risk_scoring"]
    assert (risk.input_tokens, risk.output_tokens, risk.attempts) == (1300, 900, 2)
    assert risk.cost_usd == cost_usd(MODEL, 1300, 900)
    assert summary.stages["intake"].attempts == 1
    assert summary.total.input_tokens == 600 + 800 + 1300 + 1000 + 50
    assert summary.total.output_tokens == 300 + 400 + 900 + 400 + 5
    assert summary.total.attempts == 5
    assert summary.total.cost_usd == pytest.approx(cost_usd(MODEL, 3750, 2005))


def test_report_flags_values_over_budget_and_averages_across_cases(tmp_path: Path) -> None:
    write_trace(tmp_path / "a.jsonl", "case-a", MODEL, TOKENS)
    write_trace(tmp_path / "b.jsonl", "case-b", MODEL, {s: (100, 100) for s in STAGES})
    lines: list[str] = []

    summaries = load_summaries(tmp_path.glob("*.jsonl"))
    print_report(summaries, lines.append)

    assert [s.case_id for s in summaries] == ["case-a", "case-b"]
    assert (
        lines[0]
        == f"prices as of 2026-12-02 (USD per million tokens): {MODEL}: in $8.00 / out $40.00"
    )
    risk_a = next(line for line in lines if line.startswith("risk_scoring") and "1300" in line)
    assert "1300! (1200)" in risk_a
    assert "900  (1000)" in risk_a
    assert "$0.0464  ($0.0496)" in risk_a  # 1300 * 8 + 900 * 40 per million
    assert risk_a.rstrip().endswith("2")
    assert sum(line.startswith("case total") for line in lines) == 2
    assert "mean per agent across 2 cases" in "\n".join(lines)
    means = mean_per_stage(summaries)
    assert means["risk_scoring"].input_tokens == 700
    assert means["intake"].output_tokens == 200
    assert max(len(line) for line in lines) < 100


def test_unpriced_model_prints_no_cost(tmp_path: Path) -> None:
    write_trace(tmp_path / "a.jsonl", "case-a", "test-model", TOKENS)
    lines: list[str] = []

    print_report(load_summaries([tmp_path / "a.jsonl"]), lines.append)

    assert lines[0].endswith("test-model: no price")
    assert all("$" not in line for line in lines)
    assert "n/a  (n/a)" in lines[-1]
