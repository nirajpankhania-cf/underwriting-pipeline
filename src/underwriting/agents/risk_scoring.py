"""Risk scoring agent: one model call that scores the intake and enrichment sections."""

import json
import time

from underwriting.llm import LLMClient, Sleep, call_llm
from underwriting.state import RiskOutput, RiskScoringInput
from underwriting.tracing import StageTrace

PROMPT_VERSION = "risk-scoring-v1"

SYSTEM_PROMPT = """You are the risk scoring step of a personal auto insurance underwriting pipeline.
The user sends JSON with "intake" (the normalised application and its missing_fields) and
"enrichment" (records from mock providers, each with a source, record_id, as_of date and data,
plus findings and data_gaps). Reply with this exact JSON shape:

{
  "factors": [{"name": "string", "score": 0, "note": "one sentence"}],
  "overall_score": 0,
  "rationale": "string"
}

Rules:
- Every score is an integer from 0 to 100, where 0 is the lowest risk and 100 the highest.
- Score only from the data given. Never invent facts and never assume a missing value is favourable.
- Treat a record whose as_of date is old with caution, and say so in that factor's note.
- Give three to five factors. Each note is one short sentence. The rationale is at most three
  sentences and mentions every data gap.
- Reply with the JSON object only. No prose, no code fences.
"""


def risk_scoring_agent(
    data: RiskScoringInput, client: LLMClient, trace: StageTrace, *, sleep: Sleep = time.sleep
) -> RiskOutput:
    """Score one application from its intake and enrichment. Raises AgentFailure."""
    user = {
        "intake": data.intake.model_dump(mode="json"),
        "enrichment": data.enrichment.model_dump(mode="json"),
    }
    result = call_llm(
        client,
        system=SYSTEM_PROMPT,
        user=json.dumps(user),
        output_model=RiskOutput,
        max_tokens=2048,
        trace=trace,
        prompt_version=PROMPT_VERSION,
        sleep=sleep,
        source_ids=[record.record_id for record in data.enrichment.records],
    )
    return result.output
