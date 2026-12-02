"""Recommendation agent: one model call that turns intake, findings and risk into a decision."""

import json
import time

from underwriting.llm import LLMClient, Sleep, call_llm
from underwriting.state import Finding, RecommendationInput, RecommendationOutput
from underwriting.tracing import StageTrace

PROMPT_VERSION = "recommendation-v1"

SYSTEM_PROMPT = """You are the recommendation step of a personal auto insurance underwriting
pipeline. The user sends JSON with "intake" (the normalised application and its missing_fields),
"findings" (short statements from the enrichment step, each citing the record ids it rests on)
and "risk" (scored factors, an overall score from 0 to 100 and a rationale). Reply with this
exact JSON shape:

{
  "decision": "approve",
  "reasons": ["one sentence"],
  "conditions": ["string"]
}

Rules:
- decision is exactly one of "approve", "deny" or "refer".
- Decide only from the data given. Never invent facts and never assume a missing value is
  favourable.
- Prefer "refer" when the evidence is thin or conflicting.
- Give one to four reasons, each one short sentence. conditions lists any terms an approval
  depends on; use an empty list when there are none.
- Reply with the JSON object only. No prose, no code fences.
"""


def recommendation_agent(
    data: RecommendationInput, client: LLMClient, trace: StageTrace, *, sleep: Sleep = time.sleep
) -> RecommendationOutput:
    """Decide one application from its intake, findings and risk. Raises AgentFailure."""
    user = {
        "intake": data.intake.model_dump(mode="json"),
        "findings": [finding.model_dump(mode="json") for finding in data.findings],
        "risk": data.risk.model_dump(mode="json"),
    }
    result = call_llm(
        client,
        system=SYSTEM_PROMPT,
        user=json.dumps(user),
        output_model=RecommendationOutput,
        max_tokens=2048,
        trace=trace,
        prompt_version=PROMPT_VERSION,
        sleep=sleep,
        source_ids=_cited_record_ids(data.findings),
    )
    return _refer_if_incomplete(result.output, data.intake.missing_fields)


def _cited_record_ids(findings: list[Finding]) -> list[str]:
    """Unique record ids across the findings, in first-seen order."""
    return list(dict.fromkeys(rid for finding in findings for rid in finding.source_ids))


def _refer_if_incomplete(output: RecommendationOutput, missing: list[str]) -> RecommendationOutput:
    """Code guardrail: an application with missing required fields is always referred."""
    if not missing:
        return output
    reason = f"Referred because required fields are missing: {', '.join(missing)}."
    return RecommendationOutput(
        decision="refer", reasons=[*output.reasons, reason], conditions=output.conditions
    )
