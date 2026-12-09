from reasoning.forward_chaining import (
    Rule,
    ForwardChainingEngine
)


# ==================================================
# ENERGY MANAGEMENT KNOWLEDGE BASE
# ==================================================

ENERGY_RULES = (

    # ==============================================
    # CONSUMPTION AND TARIFF WARNINGS
    # ==============================================

    Rule(
        rule_id="R01",

        name="High consumption warning",

        conditions=frozenset({
            "high_consumption_expected"
        }),

        conclusions=frozenset({
            "consumption_warning"
        }),

        explanation=(
            "Forecast consumption reaches the "
            "training-derived high-consumption threshold."
        )
    ),

    Rule(
        rule_id="R02",

        name="High electricity price warning",

        conditions=frozenset({
            "high_tariff_exists"
        }),

        conclusions=frozenset({
            "high_price_warning"
        }),

        explanation=(
            "The selected day contains high-price "
            "electricity tariff intervals."
        )
    ),

    # ==============================================
    # COMBINED RISK RULES
    # ==============================================

    Rule(
        rule_id="R03",

        name="Identify high-cost risk",

        conditions=frozenset({
            "high_consumption_during_high_tariff"
        }),

        conclusions=frozenset({
            "high_cost_risk"
        }),

        explanation=(
            "High predicted electricity consumption "
            "coincides with high electricity prices."
        )
    ),

    Rule(
        rule_id="R04",

        name="Identify cost reduction opportunity",

        conditions=frozenset({
            "high_tariff_consumption_expected",
            "cheaper_period_exists"
        }),

        conclusions=frozenset({
            "cost_reduction_opportunity"
        }),

        explanation=(
            "Electricity consumption is predicted during "
            "high-price periods and cheaper intervals "
            "are available."
        )
    ),

    # ==============================================
    # LOAD-SHIFTING RULES
    # ==============================================

    Rule(
        rule_id="R05",

        name="Identify load-shifting opportunity",

        conditions=frozenset({
            "cost_reduction_opportunity",
            "variable_tariff"
        }),

        conclusions=frozenset({
            "load_shifting_opportunity"
        }),

        explanation=(
            "Variable electricity prices provide a "
            "potential opportunity to shift flexible "
            "consumption to cheaper periods."
        )
    ),

    Rule(
        rule_id="R06",

        name="Identify appliance rescheduling candidate",

        conditions=frozenset({
            "load_shifting_opportunity",
            "flexible_appliance_available"
        }),

        conclusions=frozenset({
            "appliance_rescheduling_candidate"
        }),

        explanation=(
            "The user has confirmed that a flexible "
            "appliance is available for rescheduling."
        )
    ),

    Rule(
        rule_id="R07",

        name="Recommend feasible appliance rescheduling",

        conditions=frozenset({
            "appliance_rescheduling_candidate",
            "feasible_alternative_schedule"
        }),

        conclusions=frozenset({
            "recommend_appliance_rescheduling"
        }),

        explanation=(
            "A cheaper alternative appliance schedule "
            "has been verified against the user's "
            "operating constraints."
        )
    ),

    Rule(
        rule_id="R08",

        name="Constant tariff assessment",

        conditions=frozenset({
            "constant_tariff"
        }),

        conclusions=frozenset({
            "no_tariff_shifting_benefit"
        }),

        explanation=(
            "Electricity prices remain constant "
            "throughout the selected day. Moving the "
            "same energy usage to another time will "
            "not reduce its tariff-based energy cost."
        )
    ),

    # ==============================================
    # BUDGET MANAGEMENT RULES
    # ==============================================

    Rule(
        rule_id="R09",

        name="Daily budget warning",

        conditions=frozenset({
            "daily_budget_exceeded"
        }),

        conclusions=frozenset({
            "budget_warning"
        }),

        explanation=(
            "The predicted daily electricity charge "
            "exceeds the user-defined budget."
        )
    ),

    Rule(
        rule_id="R10",

        name="Daily budget assessment",

        conditions=frozenset({
            "daily_budget_within_limit"
        }),

        conclusions=frozenset({
            "budget_status_acceptable"
        }),

        explanation=(
            "The predicted daily electricity charge "
            "is within the user-defined budget."
        )
    ),

    Rule(
        rule_id="R11",

        name="Recommend consumption reduction",

        conditions=frozenset({
            "budget_warning",
            "no_tariff_shifting_benefit"
        }),

        conclusions=frozenset({
            "recommend_consumption_reduction"
        }),

        explanation=(
            "The predicted cost exceeds the budget "
            "and tariff-based shifting offers no "
            "saving. Review non-essential electricity "
            "consumption where practical."
        )
    ),

    Rule(
        rule_id="R12",

        name="Prioritise cost reduction",

        conditions=frozenset({
            "budget_warning",
            "load_shifting_opportunity"
        }),

        conclusions=frozenset({
            "prioritise_cost_reduction"
        }),

        explanation=(
            "The predicted cost exceeds the budget "
            "and a potential load-shifting opportunity "
            "exists."
        )
    ),

    # ==============================================
    # ADVISORY RULES
    # ==============================================

    Rule(
        rule_id="R13",

        name="Recommend reviewing consumption",

        conditions=frozenset({
            "consumption_warning"
        }),

        conclusions=frozenset({
            "recommend_consumption_review"
        }),

        explanation=(
            "Review the predicted high-consumption "
            "intervals and identify discretionary "
            "energy usage."
        )
    ),

    Rule(
        rule_id="R14",

        name="Request appliance scheduling details",

        conditions=frozenset({
            "appliance_rescheduling_candidate"
        }),

        conclusions=frozenset({
            "assess_appliance_schedule"
        }),

        explanation=(
            "Assess appliance energy requirements, "
            "cycle duration and permitted operating "
            "hours before recommending rescheduling."
        )
    ),

    Rule(
        rule_id="R15",

        name="Explain tariff saving opportunity",

        conditions=frozenset({
            "load_shifting_opportunity"
        }),

        conclusions=frozenset({
            "explain_potential_tariff_savings"
        }),

        explanation=(
            "Explain the electricity price difference "
            "between expensive and cheaper periods. "
            "Actual savings depend on the amount of "
            "flexible energy that can be shifted."
        )
    )

)

# ==================================================
# CLASSIFICATION-BASED REASONING RULES
# ==================================================

ENERGY_RULES += (

    # R16: Relative high-consumption classification
    Rule(
        rule_id="R16",

        name="Relative high consumption warning",

        conditions=frozenset({
            "relative_high_consumption_predicted"
        }),

        conclusions=frozenset({
            "relative_consumption_warning"
        }),

        explanation=(
            "The Gradient Boosting classifier predicts "
            "relatively high electricity consumption "
            "during one or more intervals, based on "
            "training-derived classification thresholds."
        )
    ),

    # R17: Classification combined with tariff knowledge
    Rule(
        rule_id="R17",

        name="Classification-based high tariff risk",

        conditions=frozenset({
            "relative_consumption_warning",
            "relative_high_during_high_tariff",
            "high_tariff_exists"
        }),

        conclusions=frozenset({
            "classification_based_cost_risk"
        }),

        explanation=(
            "Predicted HIGH consumption overlaps with "
            "expensive electricity tariff periods. "
            "Reviewing discretionary electricity usage "
            "during these intervals may be beneficial."
        )
    ),

    # R18: Low consumption during high-price periods
    Rule(
        rule_id="R18",

        name="Low consumption during high tariffs",

        conditions=frozenset({
            "relative_low_during_high_tariff",
            "high_tariff_exists"
        }),

        conclusions=frozenset({
            "predicted_low_usage_during_high_tariff"
        }),

        explanation=(
            "The classifier predicts LOW consumption "
            "during some expensive tariff intervals. "
            "This is a forecast, not confirmation of "
            "actual consumption or guaranteed savings."
        )
    ),

    # R19: Agreement between regression and classification
    Rule(
        rule_id="R19",

        name="Multi-model high consumption agreement",

        conditions=frozenset({
            "high_category_agreement_exists",
            "relative_consumption_warning"
        }),

        conclusions=frozenset({
            "multi_model_high_consumption_agreement"
        }),

        explanation=(
            "The numerical forecasting model and "
            "Gradient Boosting classifier agree on "
            "HIGH consumption during one or more "
            "intervals using identical class thresholds. "
            "Agreement provides supporting evidence "
            "but does not guarantee correctness."
        )
    ),

    # R20: Disagreement between AI models
    Rule(
        rule_id="R20",

        name="Multi-model prediction disagreement",

        conditions=frozenset({
            "high_category_disagreement_exists"
        }),

        conclusions=frozenset({
            "multi_model_prediction_uncertainty"
        }),

        explanation=(
            "The forecasting and classification models "
            "disagree on whether consumption is HIGH "
            "during one or more intervals. Recommendations "
            "should acknowledge this disagreement and "
            "avoid presenting predictions as certainty."
        )
    )

)


# ==================================================
# COMMON REASONING INTERFACE
# ==================================================

def evaluate_energy_rules(initial_facts):
    """
    Execute the energy management knowledge base
    using dynamically generated initial facts.
    """

    engine = ForwardChainingEngine(
        ENERGY_RULES
    )

    return engine.infer(initial_facts)


# ==================================================
# RULE INFORMATION FOR FUTURE DASHBOARD
# ==================================================

def get_rule_catalogue():
    """
    Return JSON-compatible descriptions of all rules.
    """

    return [

        {
            "rule_id": rule.rule_id,

            "name": rule.name,

            "conditions": sorted(
                rule.conditions
            ),

            "conclusions": sorted(
                rule.conclusions
            ),

            "explanation": rule.explanation
        }

        for rule in ENERGY_RULES

    ]


# ==================================================
# LOCAL INTEGRATION TESTING
# ==================================================

def test_scenario(
    title,
    household_id,
    forecast_date,
    model,
    budget,
    flexible_appliance
):

    from reasoning.facts import (
        generate_household_facts
    )

    fact_result = generate_household_facts(

        household_id,

        forecast_date,

        model=model,

        daily_budget_gbp=budget,

        flexible_appliance_available=(
            flexible_appliance
        )

    )

    result = evaluate_energy_rules(
        fact_result["initial_facts"]
    )

    print(f"\n{title}")
    print("=" * 70)

    print("Household:", household_id)
    print("Date:", forecast_date)
    print("Model:", model)

    print(
        f"Predicted cost: "
        f"£{fact_result['evidence']['predicted_daily_cost_gbp']:.4f}"
    )

    print("Budget:", budget)

    print("\nINITIAL FACTS")
    print("-" * 70)

    for fact in result["initial_facts"]:

        print("-", fact)

    print("\nINFERENCE TRACE")
    print("-" * 70)

    for step in result["inference_trace"]:

        print(
            f"\nIteration {step['iteration']} "
            f"| {step['rule_id']} "
            f"| {step['rule_name']}"
        )

        print(
            "Conditions:",
            step["matched_conditions"]
        )

        print(
            "New facts:",
            step["inferred_facts"]
        )

    print("\nFINAL INFERRED FACTS")
    print("-" * 70)

    for fact in result["inferred_facts"]:

        print("-", fact)

    print(
        "\nRules fired:",
        result["number_of_rules_fired"]
    )

    print(
        "Iterations:",
        result["iterations"]
    )

    return result


if __name__ == "__main__":

    print("SMARTENERGYAI ENERGY MANAGEMENT RULES")
    print("=" * 70)

    print(
        "Total knowledge base rules:",
        len(ENERGY_RULES)
    )

    test_scenario(

        "SCENARIO 1: CONSTANT ToU TARIFF",

        "MAC000048",

        "2013-11-08",

        "cnn",

        0.50,

        False

    )

    test_scenario(

        "SCENARIO 2: STANDARD TARIFF",

        "MAC000260",

        "2013-11-08",

        "random_forest",

        1.00,

        False

    )

    test_scenario(

        "SCENARIO 3: VARIABLE ToU TARIFF",

        "MAC000048",

        "2013-11-14",

        "random_forest",

        2.00,

        True

    )

    print("\nEnergy management reasoning completed.")