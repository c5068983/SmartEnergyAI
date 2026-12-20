import pytest

from reasoning.rules import (
    ENERGY_RULES,
    evaluate_energy_rules,
    get_rule_catalogue
)

from reasoning.forward_chaining import (
    ForwardChainingEngine
)


# ==================================================
# 1. EXPECTED RULE DEFINITIONS
# ==================================================

RULE_CASES = [

    (
        "R01",
        {"high_consumption_expected"},
        "consumption_warning"
    ),

    (
        "R02",
        {"high_tariff_exists"},
        "high_price_warning"
    ),

    (
        "R03",
        {"high_consumption_during_high_tariff"},
        "high_cost_risk"
    ),

    (
        "R04",
        {
            "high_tariff_consumption_expected",
            "cheaper_period_exists"
        },
        "cost_reduction_opportunity"
    ),

    (
        "R05",
        {
            "cost_reduction_opportunity",
            "variable_tariff"
        },
        "load_shifting_opportunity"
    ),

    (
        "R06",
        {
            "load_shifting_opportunity",
            "flexible_appliance_available"
        },
        "appliance_rescheduling_candidate"
    ),

    (
        "R07",
        {
            "appliance_rescheduling_candidate",
            "feasible_alternative_schedule"
        },
        "recommend_appliance_rescheduling"
    ),

    (
        "R08",
        {"constant_tariff"},
        "no_tariff_shifting_benefit"
    ),

    (
        "R09",
        {"daily_budget_exceeded"},
        "budget_warning"
    ),

    (
        "R10",
        {"daily_budget_within_limit"},
        "budget_status_acceptable"
    ),

    (
        "R11",
        {
            "budget_warning",
            "no_tariff_shifting_benefit"
        },
        "recommend_consumption_reduction"
    ),

    (
        "R12",
        {
            "budget_warning",
            "load_shifting_opportunity"
        },
        "prioritise_cost_reduction"
    ),

    (
        "R13",
        {"consumption_warning"},
        "recommend_consumption_review"
    ),

    (
        "R14",
        {"appliance_rescheduling_candidate"},
        "assess_appliance_schedule"
    ),

    (
        "R15",
        {"load_shifting_opportunity"},
        "explain_potential_tariff_savings"
    ),

    (
        "R16",
        {"relative_high_consumption_predicted"},
        "relative_consumption_warning"
    ),

    (
        "R17",
        {
            "relative_consumption_warning",
            "relative_high_during_high_tariff",
            "high_tariff_exists"
        },
        "classification_based_cost_risk"
    ),

    (
        "R18",
        {
            "relative_low_during_high_tariff",
            "high_tariff_exists"
        },
        "predicted_low_usage_during_high_tariff"
    ),

    (
        "R19",
        {
            "high_category_agreement_exists",
            "relative_consumption_warning"
        },
        "multi_model_high_consumption_agreement"
    ),

    (
        "R20",
        {"high_category_disagreement_exists"},
        "multi_model_prediction_uncertainty"
    )

]


# ==================================================
# 2. KNOWLEDGE BASE VALIDATION
# ==================================================

def test_total_number_of_rules():

    assert len(ENERGY_RULES) == 20


def test_unique_rule_identifiers():

    identifiers = [
        rule.rule_id for rule in ENERGY_RULES
    ]

    assert len(identifiers) == len(set(identifiers))


def test_expected_rule_identifiers():

    expected = {
        f"R{index:02d}"
        for index in range(1, 21)
    }

    actual = {
        rule.rule_id for rule in ENERGY_RULES
    }

    assert actual == expected


def test_rule_definitions_are_complete():

    for rule in ENERGY_RULES:

        assert rule.rule_id

        assert rule.name.strip()

        assert rule.explanation.strip()

        assert len(rule.conditions) > 0

        assert len(rule.conclusions) > 0


def test_rule_catalogue():

    catalogue = get_rule_catalogue()

    assert len(catalogue) == 20


# ==================================================
# 3. POSITIVE TESTS FOR ALL 20 RULES
# ==================================================

@pytest.mark.parametrize(
    "rule_id,conditions,conclusion",
    RULE_CASES,
    ids=[case[0] for case in RULE_CASES]
)
def test_individual_rule(
    rule_id,
    conditions,
    conclusion
):

    rule = next(
        rule
        for rule in ENERGY_RULES
        if rule.rule_id == rule_id
    )

    assert rule.conditions == frozenset(conditions)

    assert rule.conclusions == frozenset({conclusion})

    # Isolate the individual rule.
    engine = ForwardChainingEngine([rule])

    result = engine.infer(conditions)

    assert conclusion in result["inferred_facts"]

    assert result["rules_fired"] == [rule_id]

    assert result["number_of_rules_fired"] == 1


# ==================================================
# 4. NEGATIVE TESTS FOR ALL 20 RULES
# ==================================================

@pytest.mark.parametrize(
    "rule_id,conditions,conclusion",
    RULE_CASES,
    ids=[case[0] for case in RULE_CASES]
)
def test_rule_requires_all_conditions(
    rule_id,
    conditions,
    conclusion
):

    rule = next(
        rule
        for rule in ENERGY_RULES
        if rule.rule_id == rule_id
    )

    engine = ForwardChainingEngine([rule])

    # Remove each required condition individually.
    for missing_condition in conditions:

        incomplete_facts = (
            conditions - {missing_condition}
        )

        result = engine.infer(incomplete_facts)

        assert conclusion not in result["final_facts"]

        assert result["number_of_rules_fired"] == 0


# ==================================================
# 5. CONSTANT TARIFF SCENARIO
# ==================================================

def test_constant_tariff():

    result = evaluate_energy_rules({
        "constant_tariff"
    })

    inferred = set(result["inferred_facts"])

    assert "no_tariff_shifting_benefit" in inferred

    assert "load_shifting_opportunity" not in inferred

    assert "recommend_appliance_rescheduling" not in inferred


def test_constant_tariff_with_exceeded_budget():

    result = evaluate_energy_rules({

        "constant_tariff",

        "daily_budget_exceeded"

    })

    inferred = set(result["inferred_facts"])

    assert "budget_warning" in inferred

    assert "no_tariff_shifting_benefit" in inferred

    assert "recommend_consumption_reduction" in inferred

    assert "recommend_appliance_rescheduling" not in inferred


# ==================================================
# 6. HIGH CONSUMPTION SCENARIO
# ==================================================

def test_high_consumption_review_chain():

    result = evaluate_energy_rules({
        "high_consumption_expected"
    })

    inferred = set(result["inferred_facts"])

    assert "consumption_warning" in inferred

    assert "recommend_consumption_review" in inferred

    assert "R01" in result["rules_fired"]

    assert "R13" in result["rules_fired"]


# ==================================================
# 7. APPLIANCE RESCHEDULING SCENARIOS
# ==================================================

def test_successful_appliance_rescheduling():

    result = evaluate_energy_rules({

        "variable_tariff",

        "cheaper_period_exists",

        "high_tariff_consumption_expected",

        "flexible_appliance_available",

        "feasible_alternative_schedule"

    })

    inferred = set(result["inferred_facts"])

    expected = {

        "cost_reduction_opportunity",

        "load_shifting_opportunity",

        "appliance_rescheduling_candidate",

        "recommend_appliance_rescheduling"

    }

    assert expected.issubset(inferred)

    assert "R07" in result["rules_fired"]


def test_rescheduling_without_feasible_schedule():

    result = evaluate_energy_rules({

        "variable_tariff",

        "cheaper_period_exists",

        "high_tariff_consumption_expected",

        "flexible_appliance_available"

    })

    inferred = set(result["inferred_facts"])

    assert "appliance_rescheduling_candidate" in inferred

    assert "assess_appliance_schedule" in inferred

    assert "recommend_appliance_rescheduling" not in inferred

    assert "R07" not in result["rules_fired"]


def test_rescheduling_without_flexible_appliance():

    result = evaluate_energy_rules({

        "variable_tariff",

        "cheaper_period_exists",

        "high_tariff_consumption_expected",

        "feasible_alternative_schedule"

    })

    inferred = set(result["inferred_facts"])

    assert "load_shifting_opportunity" in inferred

    assert "appliance_rescheduling_candidate" not in inferred

    assert "recommend_appliance_rescheduling" not in inferred


# ==================================================
# 8. BUDGET REASONING
# ==================================================

def test_budget_within_limit():

    result = evaluate_energy_rules({
        "daily_budget_within_limit"
    })

    inferred = set(result["inferred_facts"])

    assert "budget_status_acceptable" in inferred

    assert "budget_warning" not in inferred


def test_budget_warning_with_load_shifting():

    result = evaluate_energy_rules({

        "daily_budget_exceeded",

        "variable_tariff",

        "cheaper_period_exists",

        "high_tariff_consumption_expected"

    })

    inferred = set(result["inferred_facts"])

    assert "budget_warning" in inferred

    assert "load_shifting_opportunity" in inferred

    assert "prioritise_cost_reduction" in inferred


# ==================================================
# 9. CLASSIFICATION REASONING
# ==================================================

def test_classification_high_tariff_chain():

    result = evaluate_energy_rules({

        "relative_high_consumption_predicted",

        "relative_high_during_high_tariff",

        "high_tariff_exists"

    })

    inferred = set(result["inferred_facts"])

    assert "relative_consumption_warning" in inferred

    assert "classification_based_cost_risk" in inferred

    # Relative HIGH classification must not trigger
    # the separate extreme-consumption warning.
    assert "consumption_warning" not in inferred

    assert "high_cost_risk" not in inferred

    trace = {
        item["rule_id"]: item["iteration"]
        for item in result["inference_trace"]
    }

    assert trace["R16"] < trace["R17"]


def test_relative_high_without_high_tariff():

    result = evaluate_energy_rules({
        "relative_high_consumption_predicted"
    })

    inferred = set(result["inferred_facts"])

    assert "relative_consumption_warning" in inferred

    assert "classification_based_cost_risk" not in inferred


def test_low_classification_during_high_tariff():

    result = evaluate_energy_rules({

        "relative_low_during_high_tariff",

        "high_tariff_exists"

    })

    inferred = set(result["inferred_facts"])

    assert "predicted_low_usage_during_high_tariff" in inferred

    assert "classification_based_cost_risk" not in inferred

    assert "R18" in result["rules_fired"]


def test_high_category_model_agreement():

    result = evaluate_energy_rules({

        "relative_high_consumption_predicted",

        "high_category_agreement_exists"

    })

    inferred = set(result["inferred_facts"])

    assert "multi_model_high_consumption_agreement" in inferred

    assert "R19" in result["rules_fired"]


def test_high_category_model_disagreement():

    result = evaluate_energy_rules({
        "high_category_disagreement_exists"
    })

    inferred = set(result["inferred_facts"])

    assert "multi_model_prediction_uncertainty" in inferred

    assert "R20" in result["rules_fired"]


def test_agreement_and_disagreement_can_coexist():

    result = evaluate_energy_rules({

        "relative_high_consumption_predicted",

        "high_category_agreement_exists",

        "high_category_disagreement_exists"

    })

    inferred = set(result["inferred_facts"])

    assert "multi_model_high_consumption_agreement" in inferred

    assert "multi_model_prediction_uncertainty" in inferred


# ==================================================
# 10. EMPTY AND UNRELATED FACTS
# ==================================================

def test_empty_energy_facts():

    result = evaluate_energy_rules(set())

    assert result["inferred_facts"] == []

    assert result["number_of_rules_fired"] == 0


def test_unrelated_facts():

    result = evaluate_energy_rules({
        "unrelated_test_fact"
    })

    assert result["inferred_facts"] == []

    assert result["number_of_rules_fired"] == 0