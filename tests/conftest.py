"""Fixtures shared by the agent and llm tests, and the skip rule for paid tests."""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from underwriting.tracing import StageTrace

load_dotenv()  # so the eval skip below can see the key in .env


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip every eval test when no Foundry key is set, with the reason visible under -rs."""
    if os.environ.get("ANTHROPIC_FOUNDRY_API_KEY"):
        return
    skip = pytest.mark.skip(reason="ANTHROPIC_FOUNDRY_API_KEY is not set")
    for item in items:
        if "eval" in item.keywords:
            item.add_marker(skip)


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


@pytest.fixture
def backoff_waits() -> list[float]:
    """Collects the waits a test passes as `sleep=backoff_waits.append`, so nothing sleeps."""
    return []
