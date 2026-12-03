"""The three mock applications with their expected decisions, written before the first live run."""

from importlib.resources import files
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter

from underwriting.state import Decision


class MockCase(BaseModel):
    """One synthetic personal auto application and the decision it should reach."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_decision: Decision
    application: dict[str, Any]


def load_cases() -> dict[str, MockCase]:
    """Case id to mock case, from fixtures/applications.json."""
    text = (files("underwriting") / "fixtures" / "applications.json").read_text(encoding="utf-8")
    return TypeAdapter(dict[str, MockCase]).validate_json(text)
