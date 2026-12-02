"""cost_usd prices an attempt from the config, and the budget covers every stage."""

from underwriting.costs import BUDGET, CASE_BUDGET, USD_PER_MTOK, cost_usd
from underwriting.state import STAGES


def test_priced_model_costs_input_and_output_at_their_own_rates() -> None:
    # Fable 5.2: $8 per million input tokens, $40 per million output tokens.
    assert cost_usd("claude-fable-5-2", 1_000_000, 0) == 8.0
    assert cost_usd("claude-fable-5-2", 0, 1_000_000) == 40.0
    assert cost_usd("claude-fable-5-2", 700, 400) == 700 * 8 / 1e6 + 400 * 40 / 1e6


def test_unpriced_model_has_no_cost_rather_than_a_guess() -> None:
    assert cost_usd("test-model", 1_000, 1_000) is None


def test_budget_matches_the_design_doc_and_covers_every_stage() -> None:
    assert tuple(BUDGET) == STAGES
    assert sum(b.input_tokens for b in BUDGET.values()) == CASE_BUDGET.input_tokens
    assert sum(b.output_tokens for b in BUDGET.values()) == CASE_BUDGET.output_tokens
    assert sum(b.latency_ms for b in BUDGET.values()) == CASE_BUDGET.latency_ms
    assert BUDGET["intake"].cost_usd("claude-fable-5-2") == cost_usd("claude-fable-5-2", 700, 400)
    assert "claude-fable-5-2" in USD_PER_MTOK
