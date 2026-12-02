import pytest

from underwriting.costs import BUDGET, CASE_BUDGET, USD_PER_MTOK, cost_usd
from underwriting.state import STAGES

FABLE = "claude-fable-5-2"  # $8 per million input tokens, $40 per million output tokens


# ---------- cost_usd ----------


@pytest.mark.parametrize(
    ("input_tokens", "output_tokens", "expected"),
    [
        (1_000_000, 0, 8.0),
        (0, 1_000_000, 40.0),
        (700, 400, 700 * 8 / 1e6 + 400 * 40 / 1e6),
    ],
    ids=["input_rate", "output_rate", "mixed"],
)
def test_cost_usd_priced_model_charges_each_token_kind_at_its_rate(
    input_tokens: int, output_tokens: int, expected: float
) -> None:
    assert cost_usd(FABLE, input_tokens, output_tokens) == pytest.approx(expected)


def test_cost_usd_unpriced_model_returns_none_rather_than_a_guess() -> None:
    assert cost_usd("test-model", 1_000, 1_000) is None


# ---------- BUDGET ----------


def test_budget_covers_every_stage_in_pipeline_order() -> None:
    assert tuple(BUDGET) == STAGES


def test_budget_stage_input_tokens_sum_to_case_budget() -> None:
    assert sum(b.input_tokens for b in BUDGET.values()) == CASE_BUDGET.input_tokens


def test_budget_stage_output_tokens_sum_to_case_budget() -> None:
    assert sum(b.output_tokens for b in BUDGET.values()) == CASE_BUDGET.output_tokens


def test_budget_stage_latencies_sum_to_case_budget() -> None:
    assert sum(b.latency_ms for b in BUDGET.values()) == CASE_BUDGET.latency_ms


def test_budget_cost_usd_prices_the_stage_tokens() -> None:
    assert BUDGET["intake"].cost_usd(FABLE) == pytest.approx(cost_usd(FABLE, 700, 400))


def test_budget_model_has_a_price() -> None:
    assert FABLE in USD_PER_MTOK
