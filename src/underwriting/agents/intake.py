"""Intake agent: one model call that normalises a raw application into IntakeOutput."""

import json
import time

from underwriting.llm import LLMClient, Sleep, call_llm
from underwriting.state import INTAKE_FIELDS, IntakeInput, IntakeOutput
from underwriting.tracing import StageTrace

PROMPT_VERSION = "intake-v1"

SYSTEM_PROMPT = f"""You are the intake step of a personal auto insurance underwriting pipeline.
Read the application JSON the user sends and copy its values into this exact JSON shape:

{{
  "applicant": {{
    "full_name": "string", "date_of_birth": "YYYY-MM-DD", "licence_years": 0, "postcode": "string"
  }},
  "vehicle": {{"make": "string", "model": "string", "year": 0, "estimated_value": 0.0}},
  "policy": {{
    "coverage": "third_party" or "third_party_fire_theft" or "comprehensive",
    "annual_mileage": 0
  }},
  "missing_fields": ["section.field"]
}}

Rules:
- Write numbers as numbers and dates as YYYY-MM-DD.
- Never guess. If the application does not give a value, set it to null and add its name to
  missing_fields.
- missing_fields may only contain these names: {", ".join(INTAKE_FIELDS)}.
- Reply with the JSON object only. No prose, no code fences.
"""


def intake_agent(
    data: IntakeInput, client: LLMClient, trace: StageTrace, *, sleep: Sleep = time.sleep
) -> IntakeOutput:
    """Normalise one raw application. Raises AgentFailure if no reply fits."""
    result = call_llm(
        client,
        system=SYSTEM_PROMPT,
        user=json.dumps(data.raw_application),
        output_model=IntakeOutput,
        max_tokens=1024,
        trace=trace,
        prompt_version=PROMPT_VERSION,
        sleep=sleep,
    )
    return result.output
