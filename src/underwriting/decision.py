"""The final decision: code rules applied on top of the recommendation agent's answer.

The model recommends; these rules decide whether the recommendation may stand. They only ever
move a decision to refer, never to approve or deny. Of the values they read, only the risk
score and data_gaps are a model's own word: a wrong score is not caught here, and data_gaps can
only add a refer. The rest are written by code or checked at a gate. See docs/DESIGN.md.
"""

from underwriting.state import Decision, Stage

APPROVE_BELOW = 40  # an approve stands only on a risk score under this
DENY_FROM = 60  # a deny stands only on a risk score of at least this


def final_decision(
    recommended: Decision,
    *,
    score: int,
    missing_fields: list[str],
    data_gaps: list[str],
    providers_without_data: list[str],
    fallback_stages: list[Stage],
) -> tuple[Decision, list[str]]:
    """The decision for the case, and why it differs from the recommendation when it does."""
    if recommended == "refer":
        return "refer", []
    overrides = []
    if missing_fields:
        overrides.append(f"required fields are missing: {', '.join(missing_fields)}")
    if recommended == "approve":
        if score >= APPROVE_BELOW:
            overrides.append(f"approve needs a risk score below {APPROVE_BELOW}, got {score}")
        if data_gaps:
            overrides.append(f"enrichment reported {len(data_gaps)} data gaps")
        if providers_without_data:
            overrides.append(f"no record from: {', '.join(providers_without_data)}")
        if fallback_stages:
            overrides.append(f"a fallback model answered: {', '.join(fallback_stages)}")
    elif score < DENY_FROM:
        overrides.append(f"deny needs a risk score of at least {DENY_FROM}, got {score}")
    return ("refer" if overrides else recommended), overrides
