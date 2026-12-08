import pytest

from underwriting.decision import APPROVE_BELOW, DENY_FROM, final_decision
from underwriting.state import Decision, Stage

CLEAN: tuple[list[str], list[str], list[Stage]] = ([], [], [])


def _decide(
    recommended: Decision,
    score: int,
    *,
    missing_fields: tuple[str, ...] = (),
    data_gaps: tuple[str, ...] = (),
    providers_without_data: tuple[str, ...] = (),
    fallback_stages: tuple[Stage, ...] = (),
) -> tuple[Decision, list[str]]:
    return final_decision(
        recommended,
        score=score,
        missing_fields=list(missing_fields),
        data_gaps=list(data_gaps),
        providers_without_data=list(providers_without_data),
        fallback_stages=list(fallback_stages),
    )


# ---------- final_decision: score against the recommendation ----------


@pytest.mark.parametrize(
    ("recommended", "score", "final"),
    [
        ("approve", 0, "approve"),
        ("approve", APPROVE_BELOW - 1, "approve"),
        ("approve", APPROVE_BELOW, "refer"),
        ("approve", 100, "refer"),
        ("deny", 100, "deny"),
        ("deny", DENY_FROM, "deny"),
        ("deny", DENY_FROM - 1, "refer"),
        ("deny", 0, "refer"),
        ("refer", 0, "refer"),
        ("refer", 100, "refer"),
    ],
    ids=[
        "approve-lowest-score",
        "approve-just-under-the-limit",
        "approve-at-the-limit",
        "approve-highest-score",
        "deny-highest-score",
        "deny-at-the-limit",
        "deny-just-under-the-limit",
        "deny-lowest-score",
        "refer-lowest-score",
        "refer-highest-score",
    ],
)
def test_final_decision_score_decides_whether_the_recommendation_stands(
    recommended: Decision, score: int, final: Decision
) -> None:
    decision, _ = _decide(recommended, score)

    assert decision == final


def test_final_decision_recommendation_that_stands_has_no_overrides() -> None:
    _, overrides = _decide("approve", 10)

    assert overrides == []


def test_final_decision_approve_on_a_high_score_names_the_score_in_its_override() -> None:
    _, overrides = _decide("approve", 95)

    assert ["95" in reason for reason in overrides] == [True]


# ---------- final_decision: missing fields, data gaps, providers, fallback ----------


@pytest.mark.parametrize("recommended", ["approve", "deny"], ids=["approve", "deny"])
def test_final_decision_missing_field_refers_naming_the_field(recommended: Decision) -> None:
    score = 10 if recommended == "approve" else 90

    result = _decide(recommended, score, missing_fields=("policy.annual_mileage",))

    assert result == ("refer", ["required fields are missing: policy.annual_mileage"])


def test_final_decision_approve_with_a_data_gap_refers() -> None:
    decision, _ = _decide("approve", 10, data_gaps=("claims_history: no data",))

    assert decision == "refer"


def test_final_decision_data_gap_override_gives_the_count_not_the_model_text() -> None:
    _, overrides = _decide("approve", 10, data_gaps=("claims_history: no data", "another"))

    assert overrides == ["enrichment reported 2 data gaps"]


def test_final_decision_approve_with_no_record_from_a_provider_refers_naming_it() -> None:
    # No data gap is passed: the rule must not depend on the model reporting the gap.
    result = _decide("approve", 10, providers_without_data=("claims_history", "credit_band"))

    assert result == ("refer", ["no record from: claims_history, credit_band"])


def test_final_decision_approve_after_a_fallback_answer_refers_naming_the_stage() -> None:
    result = _decide("approve", 10, fallback_stages=("risk_scoring",))

    assert result == ("refer", ["a fallback model answered: risk_scoring"])


@pytest.mark.parametrize(
    ("data_gaps", "providers_without_data", "fallback_stages"),
    [
        (("claims_history: no data",), (), ()),
        ((), ("claims_history",), ()),
        ((), (), ("risk_scoring",)),
    ],
    ids=["data-gap", "provider-without-a-record", "fallback-answer"],
)
def test_final_decision_deny_on_a_high_score_stands_despite(
    data_gaps: tuple[str, ...],
    providers_without_data: tuple[str, ...],
    fallback_stages: tuple[Stage, ...],
) -> None:
    decision, _ = _decide(
        "deny",
        90,
        data_gaps=data_gaps,
        providers_without_data=providers_without_data,
        fallback_stages=fallback_stages,
    )

    assert decision == "deny"


def test_final_decision_approve_breaking_every_rule_lists_one_override_per_rule() -> None:
    _, overrides = _decide(
        "approve",
        95,
        missing_fields=("policy.annual_mileage",),
        data_gaps=("claims_history: no data",),
        providers_without_data=("claims_history",),
        fallback_stages=("risk_scoring",),
    )

    assert len(overrides) == 5


def test_final_decision_refer_is_never_overridden() -> None:
    result = _decide(
        "refer", 10, missing_fields=("policy.annual_mileage",), fallback_stages=("intake",)
    )

    assert result == ("refer", [])
