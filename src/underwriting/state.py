"""Case record and per-agent input and output models. See docs/DESIGN.md."""

from datetime import date, datetime
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

Decision = Literal["approve", "deny", "refer"]
Stage = Literal["intake", "enrichment", "risk_scoring", "recommendation"]
StageStatus = Literal["pending", "ok", "failed", "skipped"]
CaseStatus = Literal["in_progress", "completed", "escalated"]

STAGES: tuple[Stage, ...] = get_args(Stage)


class Section(BaseModel):
    """A write-once part of the case record."""

    model_config = ConfigDict(frozen=True)


class AgentInput(BaseModel):
    """What one agent may read. Extra sections are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Applicant(Section):
    full_name: str | None = None
    date_of_birth: date | None = None
    licence_years: int | None = Field(default=None, ge=0)
    postcode: str | None = None


class Vehicle(Section):
    make: str | None = None
    model: str | None = None
    year: int | None = Field(default=None, ge=1900)
    estimated_value: float | None = Field(default=None, ge=0)


class PolicyRequest(Section):
    coverage: Literal["third_party", "third_party_fire_theft", "comprehensive"] | None = None
    annual_mileage: int | None = Field(default=None, ge=0)


INTAKE_FIELDS: tuple[str, ...] = tuple(
    f"{section}.{name}"
    for section, model in (
        ("applicant", Applicant),
        ("vehicle", Vehicle),
        ("policy", PolicyRequest),
    )
    for name in model.model_fields
)


class IntakeOutput(Section):
    applicant: Applicant
    vehicle: Vehicle
    policy: PolicyRequest
    missing_fields: list[str]

    @model_validator(mode="after")
    def missing_fields_are_the_null_fields(self) -> "IntakeOutput":
        """The decision rule reads missing_fields, so the model's list is checked, not trusted."""
        null = sorted(name for name in INTAKE_FIELDS if self._value(name) is None)
        if sorted(self.missing_fields) != null:
            raise ValueError(f"missing_fields must list exactly the null fields: {null}")
        return self

    def _value(self, field: str) -> object:
        section, _, name = field.partition(".")
        return getattr(getattr(self, section), name)


class EnrichmentRecord(Section):
    source: str
    record_id: str
    fixture_version: str
    as_of: date
    data: dict[str, Any]


class Finding(Section):
    text: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


class EnrichmentOutput(Section):
    records: list[EnrichmentRecord]
    findings: list[Finding]
    data_gaps: list[str]

    @model_validator(mode="after")
    def findings_cite_known_records(self) -> "EnrichmentOutput":
        ids = [record.record_id for record in self.records]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate record_id in records")
        cited = {source_id for finding in self.findings for source_id in finding.source_ids}
        unknown = sorted(cited - set(ids))
        if unknown:
            raise ValueError(f"findings cite record_ids not in records: {unknown}")
        return self


class RiskFactor(Section):
    name: str
    score: int = Field(ge=0, le=100)
    note: str


class RiskOutput(Section):
    factors: list[RiskFactor] = Field(min_length=1)
    overall_score: int = Field(ge=0, le=100)
    rationale: str = Field(min_length=1)


class RecommendationOutput(Section):
    decision: Decision
    reasons: list[str] = Field(min_length=1)
    conditions: list[str] = []


class IntakeInput(AgentInput):
    raw_application: dict[str, Any]


class EnrichmentInput(AgentInput):
    intake: IntakeOutput


class RiskScoringInput(AgentInput):
    intake: IntakeOutput
    enrichment: EnrichmentOutput


class RecommendationInput(AgentInput):
    intake: IntakeOutput
    findings: list[Finding]
    risk: RiskOutput


class Escalation(Section):
    failed_stage: Stage
    error: str
    attempts: int = Field(ge=0)  # 0 when the stage broke before its first model call


# The sections the four stages write, one each. Each is written once.
WRITE_ONCE = ("intake", "enrichment", "risk", "recommendation")


def _all_pending() -> dict[Stage, StageStatus]:
    return {stage: "pending" for stage in STAGES}


class CaseRecord(BaseModel):
    """One application's full state. Only the orchestrator reads or writes it.

    The four stage sections are write-once: assigning one that is already set raises.
    """

    model_config = ConfigDict(extra="forbid")

    # It names the case and trace files, so it must be a plain file name and never a path.
    case_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    trace_id: str
    created_at: datetime
    schema_version: int = 1
    raw_application: dict[str, Any]
    status: CaseStatus = "in_progress"
    stage_status: dict[Stage, StageStatus] = Field(default_factory=_all_pending)
    intake: IntakeOutput | None = None
    enrichment: EnrichmentOutput | None = None
    risk: RiskOutput | None = None
    recommendation: RecommendationOutput | None = None
    decision: Decision | None = None
    decision_overrides: list[str] = []  # why decision is refer when the recommendation is not
    escalation: Escalation | None = None
    fallback_stages: list[Stage] = []  # stages the fallback model answered

    def __setattr__(self, name: str, value: Any) -> None:
        if name in WRITE_ONCE and getattr(self, name) is not None:
            raise AttributeError(f"section {name} is already written")
        super().__setattr__(name, value)

    @model_validator(mode="after")
    def guardrails(self) -> "CaseRecord":
        if set(self.stage_status) != set(STAGES):
            raise ValueError("stage_status must contain exactly the four stages")
        if self.status == "escalated" and (self.escalation is None or self.decision != "refer"):
            raise ValueError("an escalated case needs an escalation block and decision refer")
        if self.escalation is not None and self.status != "escalated":
            raise ValueError("an escalation block requires status escalated")
        recommended = self.recommendation.decision if self.recommendation else None
        if self.decision in ("approve", "deny") and (
            self.status != "completed" or recommended != self.decision
        ):
            raise ValueError("approve or deny needs a completed case that recommends the same")
        if self.status == "completed" and not self._ran_every_stage():
            raise ValueError("a completed case needs all four sections, every stage ok, a decision")
        if self.status == "in_progress" and self.decision is not None:
            raise ValueError("a case in progress has no decision")
        overridden = self.status == "completed" and recommended != self.decision
        if overridden != bool(self.decision_overrides):
            raise ValueError("decision_overrides must explain a refer the model did not recommend")
        return self

    def _ran_every_stage(self) -> bool:
        sections = (self.intake, self.enrichment, self.risk, self.recommendation, self.decision)
        return None not in sections and set(self.stage_status.values()) == {"ok"}

    def checked_json(self) -> str:
        """The record as JSON with the guardrails re-run: assignment alone does not run them."""
        return CaseRecord.model_validate(self.model_dump()).model_dump_json(indent=2)
