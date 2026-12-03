import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from underwriting.cost_report import (
    CaseSummary,
    load_summaries,
    mean_per_stage,
    print_report,
    summarise,
)
from underwriting.costs import BUDGET, PRICES_AS_OF, cost_usd
from underwriting.llm import InvalidOutput
from underwriting.state import STAGES, Stage
from underwriting.tracing import StageTrace, Status, TraceEntry, read_trace

MODEL = "claude-fable-5-2"
FALLBACK = "nvidia/nemotron-3-ultra-550b-a55b:free"

TOKENS: dict[Stage, tuple[int, int]] = {
    "intake": (600, 300),
    "enrichment": (800, 400),
    "risk_scoring": (1300, 900),  # over the 1,200 input budget
    "recommendation": (1000, 400),
}

FLAT_TOKENS: dict[Stage, tuple[int, int]] = dict.fromkeys(STAGES, (100, 100))


def _entry(
    step: Stage,
    *,
    tokens: tuple[int, int] = (100, 100),
    status: Status = "ok",
    trace_id: str = "run-2",
    model: str = MODEL,
    duration_ms: int = 1_000,
) -> TraceEntry:
    # One live attempt as the trace records it, built directly so every number is chosen.
    input_tokens, output_tokens = tokens
    return TraceEntry(
        trace_id=trace_id,
        case_id="case-c",
        step=step,
        agent=f"{step}_agent",
        timestamp=datetime(2026, 12, 3, tzinfo=UTC),
        duration_ms=duration_ms,
        input="in",
        input_source=[],
        output="out",
        state_writes=step if status == "ok" else None,
        tokens_used=input_tokens + output_tokens,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd(model, input_tokens, output_tokens),
        attempt=1,
        status=status,
        error=None,
        model=model,
        prompt_version="v1",
        source_ids=[],
        env="local-live",
    )


def _write(path: Path, entries: list[TraceEntry]) -> Path:
    path.write_text("".join(e.model_dump_json() + "\n" for e in entries), encoding="utf-8")
    return path


# The primary times out three times on intake and the fallback answers; the rest is primary.
FALLBACK_RUN = [
    *[_entry("intake", tokens=(0, 0), status="timeout") for _ in range(3)],
    _entry("intake", model=FALLBACK),
    *[_entry(stage) for stage in STAGES[1:]],
]

# Intake answers; enrichment fails three times with growing tokens and the case escalates.
ESCALATED_RUN = [
    _entry("intake"),
    *[_entry("enrichment", tokens=(n, n), status="invalid_output") for n in (10, 20, 30)],
]

# Intake alone, twice: once at first try in 1 s, once on the third try in 3 s at 300/300.
QUICK_RUN = [_entry("intake")]
SLOW_RUN = [
    *[_entry("intake", tokens=(0, 0), status="timeout") for _ in range(2)],
    _entry("intake", tokens=(300, 300), duration_ms=3_000),
]

# The same case run twice into one trace file: a big first run, then 100/100 per stage.
TWO_RUNS = [_entry(stage, tokens=(500, 500), trace_id="run-1") for stage in STAGES] + [
    _entry(stage) for stage in STAGES
]


# One ok entry per stage; the risk scoring stage first fails once with 50/5 tokens.
def _write_trace(
    path: Path, case_id: str, model: str, stage_tokens: dict[Stage, tuple[int, int]]
) -> None:
    for stage, (input_tokens, output_tokens) in stage_tokens.items():
        trace = StageTrace(path, case_id, "t", stage, f"{stage}_agent", [], stage, "local-fake")
        if stage == "risk_scoring":
            with (  # noqa: PT012 trace.attempt must re-raise what its body raises
                pytest.raises(InvalidOutput),
                trace.attempt(model=model, prompt_version="v1", input="in", source_ids=[]) as span,
            ):
                span.input_tokens, span.output_tokens, span.status = 50, 5, "invalid_output"
                raise InvalidOutput("not json")
        with trace.attempt(
            model=model, prompt_version="v1", input="in", source_ids=[], attempt=2
        ) as span:
            span.input_tokens, span.output_tokens, span.status = input_tokens, output_tokens, "ok"


def _report_lines(summaries: list[CaseSummary]) -> list[str]:
    lines: list[str] = []
    print_report(summaries, lines.append)
    return lines


def _cells(row: str) -> list[str]:
    # The budgeted cells of a report row, as "actual[!] (budget)" with single spaces: the
    # columns are padded for the terminal, and the padding is not what these tests check.
    return re.findall(r"\S+ \(\S+\)", " ".join(row.split()))


def _over_budget(cell: str) -> bool:
    return cell.split()[0].endswith("!")


def _dollars(cell: str) -> list[float]:
    return [float(amount) for amount in re.findall(r"\$([\d.]+)", cell)]


def _price_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("prices as of ")]


def _intake_row(lines: list[str]) -> str:
    return next(line for line in lines if line.startswith("intake"))


def _risk_row(lines: list[str]) -> str:
    return next(line for line in lines if line.startswith("risk_scoring") and "1300" in line)


@pytest.fixture
def summary(tmp_path: Path) -> CaseSummary:
    _write_trace(tmp_path / "a.jsonl", "case-a", MODEL, TOKENS)
    return summarise(read_trace(tmp_path / "a.jsonl"))


# case-a over budget on risk input, case-b flat 100/100 everywhere
@pytest.fixture
def two_summaries(tmp_path: Path) -> list[CaseSummary]:
    _write_trace(tmp_path / "a.jsonl", "case-a", MODEL, TOKENS)
    _write_trace(tmp_path / "b.jsonl", "case-b", MODEL, FLAT_TOKENS)
    return load_summaries(tmp_path.glob("*.jsonl"))


@pytest.fixture
def unpriced_lines(tmp_path: Path) -> list[str]:
    _write_trace(tmp_path / "a.jsonl", "case-a", "test-model", TOKENS)
    return _report_lines(load_summaries([tmp_path / "a.jsonl"]))


# ---------- summarise ----------


def test_summarise_takes_case_id_model_env_from_the_entries(summary: CaseSummary) -> None:
    assert summary.case_id == "case-a"
    assert summary.models == (MODEL,)
    assert summary.env == "local-fake"


def test_summarise_case_answered_by_fallback_lists_primary_first() -> None:
    assert summarise(FALLBACK_RUN).models == (MODEL, FALLBACK)


def test_summarise_failed_stage_shows_its_last_attempt_tokens() -> None:
    assert summarise(ESCALATED_RUN).stages["enrichment"].input_tokens == 30


def test_summarise_failed_stage_counts_every_attempt() -> None:
    assert summarise(ESCALATED_RUN).stages["enrichment"].attempts == 3


def test_summarise_escalated_case_lists_only_the_stages_that_ran() -> None:
    assert tuple(summarise(ESCALATED_RUN).stages) == ("intake", "enrichment")


def test_summarise_retried_stage_latency_is_the_successful_attempt_duration() -> None:
    assert summarise(SLOW_RUN).stages["intake"].latency_ms == 3_000


def test_summarise_total_latency_includes_failed_attempts() -> None:
    assert summarise(SLOW_RUN).total.latency_ms == 1_000 + 1_000 + 3_000


def test_summarise_orders_stages_as_the_pipeline_runs_them(summary: CaseSummary) -> None:
    assert tuple(summary.stages) == STAGES


def test_summarise_retried_stage_uses_successful_attempt_tokens(summary: CaseSummary) -> None:
    risk = summary.stages["risk_scoring"]

    assert (risk.input_tokens, risk.output_tokens) == (1300, 900)


def test_summarise_retried_stage_counts_both_attempts(summary: CaseSummary) -> None:
    assert summary.stages["risk_scoring"].attempts == 2


def test_summarise_retried_stage_prices_the_successful_attempt(summary: CaseSummary) -> None:
    assert summary.stages["risk_scoring"].cost_usd == pytest.approx(cost_usd(MODEL, 1300, 900))


def test_summarise_stage_without_retry_counts_one_attempt(summary: CaseSummary) -> None:
    assert summary.stages["intake"].attempts == 1


def test_summarise_total_input_tokens_includes_failed_attempt(summary: CaseSummary) -> None:
    assert summary.total.input_tokens == 600 + 800 + 1300 + 1000 + 50


def test_summarise_total_output_tokens_includes_failed_attempt(summary: CaseSummary) -> None:
    assert summary.total.output_tokens == 300 + 400 + 900 + 400 + 5


def test_summarise_total_attempts_counts_every_attempt(summary: CaseSummary) -> None:
    assert summary.total.attempts == 5


def test_summarise_total_cost_includes_failed_attempt(summary: CaseSummary) -> None:
    assert summary.total.cost_usd == pytest.approx(cost_usd(MODEL, 3750, 2005))


# ---------- load_summaries ----------


def test_load_summaries_orders_cases_by_path(two_summaries: list[CaseSummary]) -> None:
    assert [s.case_id for s in two_summaries] == ["case-a", "case-b"]


def test_load_summaries_file_with_two_runs_reports_only_the_last(tmp_path: Path) -> None:
    [summary] = load_summaries([_write(tmp_path / "c.jsonl", TWO_RUNS)])

    assert summary.total.input_tokens == 4 * 100


def test_load_summaries_empty_trace_file_raises_naming_it(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.touch()

    with pytest.raises(ValueError, match=re.escape(str(empty))):
        load_summaries([empty])


# ---------- mean_per_stage ----------


def test_mean_per_stage_averages_input_tokens_across_cases(
    two_summaries: list[CaseSummary],
) -> None:
    assert mean_per_stage(two_summaries)["risk_scoring"].input_tokens == 700


def test_mean_per_stage_averages_output_tokens_across_cases(
    two_summaries: list[CaseSummary],
) -> None:
    assert mean_per_stage(two_summaries)["intake"].output_tokens == 200


def test_mean_per_stage_averages_latency_across_cases() -> None:
    means = mean_per_stage([summarise(QUICK_RUN), summarise(SLOW_RUN)])

    assert means["intake"].latency_ms == 2_000


def test_mean_per_stage_averages_cost_across_cases() -> None:
    means = mean_per_stage([summarise(QUICK_RUN), summarise(SLOW_RUN)])

    assert means["intake"].cost_usd == pytest.approx(cost_usd(MODEL, 200, 200))


def test_mean_per_stage_averages_attempts_across_cases() -> None:
    means = mean_per_stage([summarise(QUICK_RUN), summarise(SLOW_RUN)])

    assert means["intake"].attempts == 2


# ---------- print_report ----------


def test_print_report_starts_with_the_price_date(two_summaries: list[CaseSummary]) -> None:
    assert _report_lines(two_summaries)[0].startswith(f"prices as of {PRICES_AS_OF} ")


def test_print_report_flags_input_over_budget_with_bang(two_summaries: list[CaseSummary]) -> None:
    assert _cells(_risk_row(_report_lines(two_summaries)))[0] == "1300! (1200)"


def test_print_report_leaves_output_within_budget_unflagged(
    two_summaries: list[CaseSummary],
) -> None:
    assert not _over_budget(_cells(_risk_row(_report_lines(two_summaries)))[1])


def test_print_report_shows_stage_cost_next_to_budget_cost(
    two_summaries: list[CaseSummary],
) -> None:
    expected = [cost_usd(MODEL, 1300, 900), BUDGET["risk_scoring"].cost_usd(MODEL)]

    cost = _cells(_risk_row(_report_lines(two_summaries)))[3]

    assert _dollars(cost) == pytest.approx(expected, abs=0.00005)  # printed to 4 places


def test_print_report_ends_stage_row_with_attempt_count(
    two_summaries: list[CaseSummary],
) -> None:
    assert _risk_row(_report_lines(two_summaries)).split()[-1] == "2"


def test_print_report_prints_one_case_total_per_case(two_summaries: list[CaseSummary]) -> None:
    assert sum(line.startswith("case total") for line in _report_lines(two_summaries)) == 2


def test_print_report_mean_header_names_the_case_count(
    two_summaries: list[CaseSummary],
) -> None:
    assert "mean per agent across 2 cases" in "\n".join(_report_lines(two_summaries))


def test_print_report_keeps_every_line_under_100_characters(
    two_summaries: list[CaseSummary],
) -> None:
    assert max(len(line) for line in _report_lines(two_summaries)) < 100


def test_print_report_unpriced_model_header_says_no_price(unpriced_lines: list[str]) -> None:
    rates = [line.split(": ", 1)[1] for line in _price_lines(unpriced_lines)]

    assert rates == ["test-model: no price"]


def test_print_report_unpriced_model_prints_no_dollar_amount(unpriced_lines: list[str]) -> None:
    assert [line for line in unpriced_lines if "$" in line] == []


def test_print_report_unpriced_model_shows_na_for_case_total_cost(
    unpriced_lines: list[str],
) -> None:
    assert _cells(unpriced_lines[-1])[3] == "n/a (n/a)"


def test_print_report_file_with_two_runs_says_the_earlier_run_is_not_counted(
    tmp_path: Path,
) -> None:
    lines = _report_lines(load_summaries([_write(tmp_path / "c.jsonl", TWO_RUNS)]))

    assert "not counted: 1 earlier run in the same trace file" in lines


def test_print_report_case_answered_by_fallback_names_both_models_in_its_header() -> None:
    lines = _report_lines([summarise(FALLBACK_RUN)])

    assert f"case case-c  model={MODEL},{FALLBACK}  env=local-live" in lines


def test_print_report_case_answered_by_fallback_prints_a_price_line_per_model() -> None:
    lines = _report_lines([summarise(FALLBACK_RUN)])

    models = [line.split(": ")[1] for line in _price_lines(lines)]

    assert models == sorted([MODEL, FALLBACK])


def test_print_report_flags_latency_over_budget_with_bang() -> None:
    lines = _report_lines([summarise([_entry("intake", duration_ms=6_000)])])

    assert _over_budget(_cells(_intake_row(lines))[2])


def test_print_report_flags_cost_over_budget_with_bang() -> None:
    # 1000 tokens each way costs more than the intake budget of 700 in and 400 out.
    lines = _report_lines([summarise([_entry("intake", tokens=(1_000, 1_000))])])

    assert _over_budget(_cells(_intake_row(lines))[3])
