"""Intake agent: one model call that normalises a raw application into IntakeOutput."""

import json
import time
from collections.abc import Iterator
from datetime import date

from pydantic import ValidationInfo, model_validator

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


def _leaves(value: object) -> Iterator[object]:
    """Every value in a free-form application, whatever its field names or nesting."""
    if isinstance(value, dict):
        for child in value.values():
            yield from _leaves(child)
    elif isinstance(value, list):
        for child in value:
            yield from _leaves(child)
    else:
        yield value


def _folded(text: str) -> str:
    return " ".join(text.split()).casefold()


def _as_date(value: object) -> date | None:
    try:
        return date.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None


# The wordings a form may use for each cover, folded, with _ and - read as spaces. The model
# maps free text to the enum, so the gate cannot match coverage letter for letter.
_COVERAGE_WORDINGS = {
    "third_party": {"third party", "third party only", "tpo"},
    "third_party_fire_theft": {"third party fire and theft", "third party fire theft", "tpft"},
    "comprehensive": {"comprehensive", "fully comprehensive", "fully comp"},
}


def _asks_for(cover: object, form: list[object]) -> bool:
    """Whether some text on the form is a known wording of this cover."""
    texts = {_folded(v.replace("_", " ").replace("-", " ")) for v in form if isinstance(v, str)}
    return bool(texts & _COVERAGE_WORDINGS[str(cover)])


def _on_form(value: object, form: list[object]) -> bool:
    """Whether the form gives this value: text whatever its case and spacing, a date as ISO
    text, a number as a number."""
    if isinstance(value, date):
        return value in {_as_date(v) for v in form}
    if isinstance(value, str):
        return _folded(value) in {_folded(v) for v in form if isinstance(v, str)}
    # True equals 1, so a yes on the form is not a number.
    return value in [v for v in form if isinstance(v, int | float) and not isinstance(v, bool)]


class _IntakeReply(IntakeOutput):
    """What the model returns. Enrichment lookups and the missing-fields rule read its values."""

    @model_validator(mode="after")
    def values_are_on_the_form(self, info: ValidationInfo) -> "_IntakeReply":
        """Part of the gate: the model copies each value from the form, it never supplies one."""
        form = list(_leaves(info.context["raw_application"] if info.context else {}))
        for name in INTAKE_FIELDS:
            value = self._value(name)
            check = _asks_for if name == "policy.coverage" else _on_form
            if value is not None and not check(value, form):
                raise ValueError(f"{name} is not on the application")
        return self


def intake_agent(
    data: IntakeInput, client: LLMClient, trace: StageTrace, *, sleep: Sleep = time.sleep
) -> IntakeOutput:
    """Normalise one raw application. Raises AgentFailure if no reply fits."""
    result = call_llm(
        client,
        system=SYSTEM_PROMPT,
        user=json.dumps(data.raw_application),
        output_model=_IntakeReply,
        max_tokens=1024,
        trace=trace,
        prompt_version=PROMPT_VERSION,
        sleep=sleep,
        context={"raw_application": data.raw_application},
    )
    return IntakeOutput.model_validate(result.output.model_dump())
