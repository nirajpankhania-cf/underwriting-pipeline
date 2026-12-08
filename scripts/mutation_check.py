"""Break the source one known way at a time and check that the fast tests notice.

Usage: python scripts/mutation_check.py   (exit code 1 on a survivor or a stale mutation)

Each mutation replaces one piece of text in one file under src/, runs the fast suite, and
puts the file back. A mutation is killed when the suite fails and SURVIVED when it passes,
which means no test guards that behaviour. Every old text must appear exactly once, so a
refactor that moves it makes the check fail instead of silently testing nothing. The script
refuses to start unless src/ has no uncommitted changes, because it rewrites files there.
"""

import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
PYTEST = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"]


class Mutation(NamedTuple):
    name: str
    file: str
    old: str
    new: str


def _prompt_emptied(agent: str) -> Mutation:
    return Mutation(
        f"{agent} system prompt emptied",
        f"src/underwriting/agents/{agent}.py",
        "SYSTEM_PROMPT = ",
        'SYSTEM_PROMPT = ""\n_UNUSED = ',
    )


MUTATIONS = [
    Mutation(
        "orchestrator forces the decision to refer",
        "src/underwriting/pipeline.py",
        "            _decide(record)\n",
        '            _decide(record)\n            record.decision = "refer"\n',
    ),
    Mutation(
        "case not saved while in progress",
        "src/underwriting/pipeline.py",
        "    cases_dir.mkdir(parents=True, exist_ok=True)\n",
        '    if record.status == "in_progress":\n        return\n'
        "    cases_dir.mkdir(parents=True, exist_ok=True)\n",
    ),
    Mutation(
        "recommendation trace reads the whole enrichment",
        "src/underwriting/pipeline.py",
        'reads = ["intake", "enrichment.findings", "risk"]',
        'reads = ["intake", "enrichment", "risk"]',
    ),
    Mutation(
        "error message keeps every line",
        "src/underwriting/llm.py",
        '    return text.partition("\\n")[0]',
        "    return text",
    ),
    Mutation(
        "CI checked after a live client",
        "src/underwriting/llm.py",
        '    if os.environ.get("CI"):\n        return "ci"\n'
        "    primary = client.primary if isinstance(client, FallbackClient) else client\n"
        '    if primary.live:\n        return "local-live"\n',
        "    primary = client.primary if isinstance(client, FallbackClient) else client\n"
        '    if primary.live:\n        return "local-live"\n'
        '    if os.environ.get("CI"):\n        return "ci"\n',
    ),
    Mutation(
        "risk score bounds exclusive",
        "src/underwriting/state.py",
        "    overall_score: int = Field(ge=0, le=100)",
        "    overall_score: int = Field(gt=0, lt=100)",
    ),
    Mutation(
        "escalated case may carry approve",
        "src/underwriting/state.py",
        '(self.escalation is None or self.decision != "refer")',
        "(self.escalation is None)",
    ),
    Mutation(
        "stage inputs ignore extra sections",
        "src/underwriting/state.py",
        'model_config = ConfigDict(extra="forbid", frozen=True)',
        'model_config = ConfigDict(extra="ignore", frozen=True)',
    ),
    Mutation(
        "Foundry reply keeps non-text blocks",
        "src/underwriting/foundry.py",
        ' for block in response.content if block.type == "text")',
        " for block in response.content)",
    ),
    Mutation(
        "OpenAI reply may be None",
        "src/underwriting/openai_compat.py",
        'text = choice.message.content or ""',
        "text = choice.message.content",
    ),
    Mutation(
        "OpenAI reply without usage crashes",
        "src/underwriting/openai_compat.py",
        " if usage else (0, 0)",
        "",
    ),
    Mutation(
        "cost report drops a stage with no ok attempt",
        "src/underwriting/cost_report.py",
        " or attempts[-1:]",
        "",
    ),
    Mutation(
        "cost report latency is zero",
        "src/underwriting/cost_report.py",
        "latency_ms=sum(e.duration_ms for e in entries),",
        "latency_ms=0,",
    ),
    Mutation(
        "approve stands with no record from a provider",
        "src/underwriting/decision.py",
        "        if providers_without_data:\n",
        "        if False:\n",
    ),
    Mutation(
        "claims and credit looked up by name alone",
        "src/underwriting/agents/enrichment.py",
        '    return f"{applicant.full_name}|{applicant.date_of_birth.isoformat()}"',
        "    return applicant.full_name",
    ),
    Mutation(
        "intake text not checked against the form",
        "src/underwriting/agents/intake.py",
        "        return _folded(value) in {_folded(v) for v in form if isinstance(v, str)}",
        "        return True",
    ),
    Mutation(
        "intake number not checked against the form",
        "src/underwriting/agents/intake.py",
        "    return value in [v for v in form if isinstance(v, int | float)"
        " and not isinstance(v, bool)]",
        "    return True",
    ),
    Mutation(
        "intake coverage not checked against the form",
        "src/underwriting/agents/intake.py",
        "    return bool(texts & _COVERAGE_WORDINGS[str(cover)])",
        "    return True",
    ),
    *map(_prompt_emptied, ["intake", "enrichment", "risk_scoring", "recommendation"]),
]


def stale(root: Path, mutations: list[Mutation]) -> list[str]:
    """One line per mutation whose old text does not appear exactly once in its file."""
    found = []
    for m in mutations:
        count = (root / m.file).read_text(encoding="utf-8").count(m.old)
        if count != 1:
            found.append(f"STALE     {m.name}: old text found {count} times in {m.file}")
    return found


def _passes(root: Path) -> bool:
    return subprocess.run(PYTEST, cwd=root, capture_output=True, check=False).returncode == 0  # noqa: S603 a fixed argv


def _killed(root: Path, m: Mutation) -> bool:
    path = root / m.file
    original = path.read_text(encoding="utf-8")
    try:
        path.write_text(original.replace(m.old, m.new), encoding="utf-8")
        return not _passes(root)
    finally:
        path.write_text(original, encoding="utf-8")


def _src_is_clean(root: Path) -> bool:
    git = shutil.which("git") or "git"
    status = subprocess.run(  # noqa: S603 a fixed argv
        [git, "status", "--porcelain", "src"], cwd=root, capture_output=True, text=True, check=True
    )
    return status.stdout == ""


def main() -> None:
    if not _src_is_clean(ROOT):
        sys.exit("src/ has uncommitted changes; commit or stash them first")
    if problems := stale(ROOT, MUTATIONS):
        sys.exit("\n".join(problems))
    if not _passes(ROOT):
        sys.exit("the fast suite fails before any mutation; fix that first")
    survivors = 0
    for m in MUTATIONS:
        killed = _killed(ROOT, m)
        survivors += not killed
        print(f"{'killed' if killed else 'SURVIVED':9} {m.name}")
    sys.exit(1 if survivors else 0)


if __name__ == "__main__":
    main()
