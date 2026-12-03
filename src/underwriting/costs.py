"""Model prices, the docs/DESIGN.md budget, and the cost formula. The one place prices live."""

from dataclasses import dataclass
from datetime import date

from underwriting.state import Stage

# Verified at PRICE_SOURCE on PRICES_AS_OF. Claude in Microsoft Foundry bills through the Azure
# Marketplace at these standard per-model rates (a US Data Zone deployment would add 1.1x).
PRICES_AS_OF = date(2026, 12, 2)
PRICE_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"


@dataclass(frozen=True)
class Price:
    """USD per million tokens. Keyed by the model string the trace records."""

    input_usd: float
    output_usd: float


USD_PER_MTOK: dict[str, Price] = {
    "claude-fable-5-2": Price(input_usd=8.0, output_usd=40.0),
    "claude-fable-5-1": Price(input_usd=10.0, output_usd=50.0),
    "claude-opus-5-5": Price(input_usd=4.0, output_usd=20.0),
    "claude-sonnet-5-5": Price(input_usd=2.0, output_usd=10.0),
    "claude-haiku-5-5": Price(input_usd=0.10, output_usd=0.50),  # prompts up to 100K tokens
    # Fallback models. OpenRouter lists the first as free (checked 3 December 2026); the second
    # runs locally under Ollama.
    "nvidia/nemotron-3-ultra-550b-a55b:free": Price(input_usd=0.0, output_usd=0.0),
    "qwen3-coder:latest": Price(input_usd=0.0, output_usd=0.0),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """What one attempt cost, or None when the model has no price (the test fake)."""
    price = USD_PER_MTOK.get(model)
    if price is None:
        return None
    return (input_tokens * price.input_usd + output_tokens * price.output_usd) / 1_000_000


@dataclass(frozen=True)
class Budget:
    """One successful attempt per agent, or one whole case. From docs/DESIGN.md."""

    input_tokens: int
    output_tokens: int
    latency_ms: int

    def cost_usd(self, model: str) -> float | None:
        return cost_usd(model, self.input_tokens, self.output_tokens)


BUDGET: dict[Stage, Budget] = {
    "intake": Budget(input_tokens=700, output_tokens=400, latency_ms=5_000),
    "enrichment": Budget(input_tokens=900, output_tokens=500, latency_ms=5_000),
    "risk_scoring": Budget(input_tokens=1_200, output_tokens=1_000, latency_ms=5_000),
    "recommendation": Budget(input_tokens=1_200, output_tokens=500, latency_ms=5_000),
}

CASE_BUDGET = Budget(input_tokens=4_000, output_tokens=2_400, latency_ms=20_000)
