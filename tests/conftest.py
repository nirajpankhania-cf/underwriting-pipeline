"""Fixtures shared by the agent and llm tests."""

from pathlib import Path

import pytest

from underwriting import llm
from underwriting.tracing import StageTrace


@pytest.fixture
def trace(tmp_path: Path) -> StageTrace:
    """A stage trace that writes to a throwaway file."""
    return StageTrace(
        path=tmp_path / "trace.jsonl",
        case_id="case-test",
        trace_id="trace-test",
        step="test",
        agent="test_agent",
        input_source=["raw_application"],
        state_writes="test",
        env="local-fake",
    )


@pytest.fixture(autouse=True)
def backoff_waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the backoff waits instead of sleeping, so the suite stays fast."""
    waits: list[float] = []
    monkeypatch.setattr(llm, "sleep", waits.append)
    return waits
