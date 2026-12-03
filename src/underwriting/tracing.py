"""One JSONL entry per model attempt, written by a context manager that call_llm must use."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ValidationError

from underwriting.costs import cost_usd

Status = Literal["ok", "timeout", "invalid_output", "error"]
Env = Literal["ci", "local-live", "local-fake"]


class TraceEntry(BaseModel):
    """Everything about one model attempt. Field order follows CLAUDE.md rule 6."""

    trace_id: str
    case_id: str
    step: str
    agent: str
    timestamp: datetime
    duration_ms: int
    input: str
    input_source: list[str]
    output: str | None
    state_writes: str | None
    tokens_used: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None when the model has no price in costs.py
    attempt: int
    status: Status
    error: str | None
    model: str
    prompt_version: str
    source_ids: list[str]
    env: Env


@dataclass
class Span:
    """What call_llm learns during one attempt. Filled in before the span closes."""

    output: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    status: Status = "error"
    error: str | None = None


@dataclass(frozen=True)
class StageTrace:
    """Built by the orchestrator for one stage; carries what call_llm cannot know itself."""

    path: Path
    case_id: str
    trace_id: str
    step: str
    agent: str
    input_source: list[str]
    state_writes: str
    env: Env
    entries: list[TraceEntry] = field(default_factory=list)

    @contextmanager
    def attempt(
        self,
        *,
        model: str,
        prompt_version: str,
        input: str,
        source_ids: list[str],
        attempt: int = 1,
    ) -> Iterator[Span]:
        """Record one attempt whether it succeeds or raises."""
        span = Span()
        started = datetime.now(UTC)
        clock = perf_counter()
        try:
            yield span
        except Exception as exc:
            span.error = span.error or f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry = TraceEntry(
                trace_id=self.trace_id,
                case_id=self.case_id,
                step=self.step,
                agent=self.agent,
                timestamp=started,
                duration_ms=int((perf_counter() - clock) * 1000),
                input=input,
                input_source=self.input_source,
                output=span.output,
                state_writes=self.state_writes if span.status == "ok" else None,
                tokens_used=span.input_tokens + span.output_tokens,
                input_tokens=span.input_tokens,
                output_tokens=span.output_tokens,
                cost_usd=cost_usd(model, span.input_tokens, span.output_tokens),
                attempt=attempt,
                status=span.status,
                error=span.error,
                model=model,
                prompt_version=prompt_version,
                source_ids=source_ids,
                env=self.env,
            )
            self.entries.append(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(entry.model_dump_json() + "\n")

    def tokens_used(self) -> int:
        return sum(entry.tokens_used for entry in self.entries)

    def cost_usd(self) -> float | None:
        """Every attempt's cost added up, or None when none of them was priced."""
        priced = [entry.cost_usd for entry in self.entries if entry.cost_usd is not None]
        return sum(priced) if priced else None


def read_trace(path: Path) -> list[TraceEntry]:
    """Every entry in a trace file. A line that is not a whole entry raises ValueError."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [_parse_line(path, number, line) for number, line in enumerate(lines, start=1)]


def _parse_line(path: Path, number: int, line: str) -> TraceEntry:
    try:
        return TraceEntry.model_validate_json(line)
    except ValidationError as exc:
        # A run killed in the middle of an append leaves part of a line at the end.
        raise ValueError(f"{path} line {number}: not a complete trace entry") from exc


def print_trace(path: Path) -> None:
    """Pretty-print one trace file for the terminal."""
    for entry in read_trace(path):
        print(f"{'=' * 20} {entry.step} / {entry.agent} (attempt {entry.attempt}) {'=' * 20}")
        print(f"status={entry.status} duration_ms={entry.duration_ms} env={entry.env}")
        print(
            f"tokens in/out/total={entry.input_tokens}/{entry.output_tokens}/{entry.tokens_used}"
            f" cost_usd={entry.cost_usd} model={entry.model} prompt={entry.prompt_version}"
        )
        print(f"reads={entry.input_source} writes={entry.state_writes} sources={entry.source_ids}")
        if entry.error:
            print(f"error: {entry.error}")
        print(f"input:\n{entry.input}")
        print(f"output:\n{entry.output}")
        print()


if __name__ == "__main__":
    print_trace(Path(sys.argv[1]))
