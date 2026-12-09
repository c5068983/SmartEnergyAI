import json

from services.cost_service import estimate_household_cost
from services.classification_service import classify_household

from services.appliance_service import (
    optimise_appliance_schedule
)

from reasoning.facts import (
    generate_facts,
    add_classification_facts
)

from reasoning.rules import evaluate_energy_rules


# ==================================================
# 1. RECOMMENDATION DEFINITIONS
# ==================================================

RECOMMENDATIONS = {

    "consumption_warning": {
        "category": "consumption",
        "severity": "warning",
        "title": "High consumption expected",
        "message": (
            "Review predicted high-consumption intervals."
        )
    },

    "high_price_warning": {
        "category": "tariff",
        "severity": "warning",
        "title": "High electricity prices",
        "message": (
            "High-price electricity intervals are "
            "scheduled for the selected day."
        )
    },

    "high_cost_risk": {
        "category": "cost",
        "severity": "warning",
        "title": "High-cost risk",
        "message": (
            "High predicted consumption coincides "
            "with expensive electricity prices."
        )
    },

    "budget_warning": {
        "category": "budget",
        "severity": "warning",
        "title": "Daily budget exceeded",
        "message": (
            "Estimated electricity charges exceed "
            "your specified daily budget."
        )
    },

    "budget_status_acceptable": {
        "category": "budget",
        "severity": "success",
        "title": "Within daily budget",
        "message": (
            "Estimated electricity charges are "
            "within your specified budget."
        )
    },

    "no_tariff_shifting_benefit": {
        "category": "tariff",
        "severity": "info",
        "title": "Constant electricity prices",
        "message": (
            "Rescheduling the same energy usage "
            "will not reduce tariff-based costs today."
        )
    },

    "recommend_consumption_reduction": {
        "category": "consumption",
        "severity": "info",
        "title": "Review discretionary consumption",
        "message": (
            "Consider reducing non-essential "
            "electricity consumption where practical."
        )
    },

    "recommend_consumption_review": {
        "category": "consumption",
        "severity": "info",
        "title": "Review consumption patterns",
        "message": (
            "Identify discretionary electricity usage "
            "during predicted high-consumption periods."
        )
    },

    "load_shifting_opportunity": {
        "category": "appliance",
        "severity": "info",
        "title": "Potential load-shifting opportunity",
        "message": (
            "Cheaper electricity periods are available "
            "for potentially flexible consumption."
        )
    },

    "prioritise_cost_reduction": {
        "category": "cost",
        "severity": "warning",
        "title": "Prioritise cost reduction",
        "message": (
            "The estimated cost exceeds the budget "
            "and cheaper tariff periods are available."
        )
    },

    "assess_appliance_schedule": {
        "category": "appliance",
        "severity": "info",
        "title": "Appliance scheduling assessment",
        "message": (
            "Provide appliance energy requirements, "
            "duration and permitted operating hours."
        )
    }

}


# ==================================================
# 1A. CLASSIFICATION-BASED RECOMMENDATIONS (R16–R20)
# ==================================================

CLASSIFICATION_RECOMMENDATION_FACTS = frozenset({
    "relative_consumption_warning",
    "classification_based_cost_risk",
    "predicted_low_usage_during_high_tariff",
    "multi_model_high_consumption_agreement",
    "multi_model_prediction_uncertainty"
})


def build_classification_recommendations(inferred_facts, evidence):
    """Translate inferred classification facts into evidence-based messages."""
    active = CLASSIFICATION_RECOMMENDATION_FACTS.intersection(inferred_facts)
    if not active:
        return []

    # A classification conclusion must have supporting evidence.
    classification = evidence["classification"]
    model_names = {
        "cnn": "CNN",
        "random_forest": "Random Forest",
        "baseline": "Persistence baseline"
    }
    forecast_model = model_names[classification["forecasting_model"]]
    thresholds = classification["class_thresholds"]
    upper = thresholds["upper_threshold_kwh"]
    recommendations = []

    def add(fact, category, severity, title, message, times):
        if fact in active:
            recommendations.append({
                "fact": fact,
                "category": category,
                "severity": severity,
                "title": title,
                "message": message,
                "affected_times_gmt": list(times)
            })

    add(
        "relative_consumption_warning", "consumption", "warning",
        "Relatively high consumption predicted",
        f"Gradient Boosting predicts HIGH consumption during "
        f"{classification['classification_high_intervals']} half-hour intervals "
        f"(HIGH starts at approximately {upper:.3f} kWh per interval). "
        "This is a training-derived category, not an abnormal-use or safety warning. "
        "Review discretionary usage where practical.",
        classification["classification_high_times"]
    )
    add(
        "classification_based_cost_risk", "cost", "warning",
        "Classification-based cost risk",
        f"{classification['classification_high_tariff_intervals']} predicted HIGH "
        "consumption intervals overlap with HIGH electricity tariffs. "
        "Consider reviewing flexible electricity usage during these periods. "
        "Actual costs and savings may differ from estimates.",
        classification["classification_high_tariff_times"]
    )
    add(
        "predicted_low_usage_during_high_tariff", "tariff", "info",
        "Predicted LOW usage during high prices",
        f"Gradient Boosting predicts LOW consumption during "
        f"{classification['classification_low_high_tariff_intervals']} HIGH-tariff "
        "intervals. This does not guarantee low actual usage or savings, "
        "and is not a recommendation to increase consumption.",
        classification["classification_low_high_tariff_times"]
    )
    add(
        "multi_model_high_consumption_agreement", "model_agreement", "info",
        "Multi-model HIGH consumption agreement",
        f"{forecast_model} and Gradient Boosting both predict HIGH consumption "
        f"during {classification['high_agreement_intervals']} intervals. "
        "Their agreement supports reviewing those periods but does not "
        "guarantee that either model is correct.",
        classification["high_agreement_times"]
    )
    add(
        "multi_model_prediction_uncertainty", "model_agreement", "warning",
        "Multi-model prediction uncertainty",
        f"{forecast_model} and Gradient Boosting disagree on whether consumption "
        f"is HIGH during {classification['high_disagreement_intervals']} intervals. "
        f"Overall category agreement is {classification['model_agreement_percent']:.2f}%. "
        "Agreement is not a measured accuracy or probability of correctness. "
        "Interpret forecasts cautiously before making decisions.",
        classification["high_disagreement_times"]
    )
    return recommendations


# ==================================================
# 2. GENERATE USER-FACING RECOMMENDATIONS
# ==================================================

def build_recommendations(
    reasoning_result,
    evidence,
    appliance_schedule=None
):

    recommendations = []

    inferred_facts = set(
        reasoning_result["inferred_facts"]
    )

    for fact, definition in RECOMMENDATIONS.items():

        if fact not in inferred_facts:
            continue

        # Scheduling details have already been assessed
        if (
            fact == "assess_appliance_schedule"
            and appliance_schedule is not None
        ):
            continue

        recommendations.append({

            "fact": fact,

            **definition

        })

    # Add numerical tariff saving explanation
    if "explain_potential_tariff_savings" in inferred_facts:

        difference = evidence[
            "price_difference_gbp_per_kwh"
        ]

        recommendations.append({

            "fact": "explain_potential_tariff_savings",

            "category": "tariff",

            "severity": "info",

            "title": "Potential tariff savings",

            "message": (
                f"The difference between the highest "
                f"and lowest electricity price is "
                f"£{difference:.4f} per kWh. "
                "Actual savings depend on feasible "
                "flexible appliance usage."
            )

        })

    # Add verified appliance recommendation
    if (
        "recommend_appliance_rescheduling" in inferred_facts
        and appliance_schedule is not None
    ):

        original = appliance_schedule[
            "original_schedule"
        ]

        optimised = appliance_schedule[
            "optimised_schedule"
        ]

        savings = appliance_schedule[
            "potential_saving_gbp"
        ]

        appliance_name = appliance_schedule[
            "appliance_name"
        ]

        recommendations.append({

            "fact": "recommend_appliance_rescheduling",

            "category": "appliance",

            "severity": "success",

            "title": f"Reschedule {appliance_name}",

            "message": (
                f"Consider moving the appliance cycle "
                f"from {original['start_time']} "
                f"to {optimised['start_time']} GMT, "
                f"subject to safe operation. "
                f"Estimated appliance saving: "
                f"£{savings:.4f} per cycle."
            )

        })

    # Explain why no alternative was selected
    if (
        appliance_schedule is not None
        and not appliance_schedule[
            "feasible_alternative_schedule"
        ]
    ):

        recommendations.append({

            "fact": "no_cheaper_appliance_schedule",

            "category": "appliance",

            "severity": "info",

            "title": "Retain original appliance schedule",

            "message": (
                "No cheaper alternative was found "
                "within the permitted operating hours."
            )

        })

    # Append only the classification recommendations inferred by R16–R20.
    recommendations.extend(
        build_classification_recommendations(inferred_facts, evidence)
    )

    # Prioritise warnings, followed by positive
    # recommendations and informational messages
    priority = {

        "warning": 0,

        "success": 1,

        "info": 2

    }

    recommendations.sort(

        key=lambda item: priority[item["severity"]]

    )

    return recommendations


# ==================================================
# 3. COMMON RECOMMENDATION INTERFACE
# ==================================================

def generate_recommendations(
    household_id,
    forecast_date,
    model="cnn",
    split="test",
    daily_budget_gbp=None,
    flexible_appliance_available=False,
    appliance=None,
    include_classification=True
):
    """
    Generate intelligent energy management
    recommendations using forecasting services,
    appliance optimisation and Forward Chaining.

    Classification is enabled by default. Set include_classification=False
    to run the original numerical-forecast-only reasoning path.
    """

    # Reason about one selected forecast at a time
    if model not in (
        "cnn",
        "random_forest",
        "baseline"
    ):

        raise ValueError(
            "Select cnn, random_forest or baseline."
        )

    if not isinstance(
        flexible_appliance_available, bool
    ):

        raise ValueError(
            "Flexible appliance availability "
            "must be True or False."
        )

    if not isinstance(include_classification, bool):
        raise ValueError("include_classification must be True or False.")

    # ==============================================
    # STEP 1: ESTIMATE HOUSEHOLD COST
    # ==============================================

    cost_result = estimate_household_cost(

        household_id,

        forecast_date,

        model=model,

        split=split

    )

    # ==============================================
    # STEP 2: GENERATE INITIAL FACTS
    # ==============================================

    fact_result = generate_facts(

        cost_result,

        model=model,

        daily_budget_gbp=daily_budget_gbp,

        flexible_appliance_available=(
            flexible_appliance_available
        )

    )

    # STEP 2A: ENRICH FACTS WITH THE DEDICATED CLASSIFIER
    # Use the same household, date and split as the numerical forecast.
    # Do not use actual future consumption in the reasoning path.
    classification_result = None
    if include_classification:
        classification_result = classify_household(
            household_id=household_id,
            forecast_date=forecast_date,
            split=split
        )
        fact_result = add_classification_facts(
            fact_result,
            cost_result,
            classification_result,
            model=model
        )

    initial_facts = set(
        fact_result["initial_facts"]
    )

    evidence = fact_result["evidence"]

    appliance_schedule = None

    # ==============================================
    # STEP 3: OPTIMISE APPLIANCE SCHEDULE
    # ==============================================

    if appliance is not None:

        if not isinstance(appliance, dict):

            raise ValueError(
                "Appliance details must be a dictionary."
            )

        if not flexible_appliance_available:

            raise ValueError(
                "Confirm that the appliance is flexible "
                "before requesting rescheduling."
            )

        required_fields = {

            "appliance_name",

            "energy_kwh",

            "duration_intervals",

            "original_start"

        }

        optional_fields = {

            "earliest_start",

            "latest_finish"

        }

        if not required_fields.issubset(appliance):

            raise ValueError(
                "Required appliance details are missing."
            )

        if set(appliance) - (
            required_fields | optional_fields
        ):

            raise ValueError(
                "Unsupported appliance parameters."
            )

        appliance_schedule = optimise_appliance_schedule(

            household_id=household_id,

            forecast_date=forecast_date,

            split=split,

            **appliance

        )

        if appliance_schedule[
            "feasible_alternative_schedule"
        ]:

            initial_facts.add(
                "feasible_alternative_schedule"
            )

        evidence["appliance_schedule"] = (
            appliance_schedule
        )

    # ==============================================
    # STEP 4: EXECUTE FORWARD CHAINING
    # ==============================================

    reasoning_result = evaluate_energy_rules(
        initial_facts
    )

    # ==============================================
    # STEP 5: GENERATE RECOMMENDATIONS
    # ==============================================

    recommendations = build_recommendations(

        reasoning_result,

        evidence,

        appliance_schedule

    )

    # ==============================================
    # STEP 6: STANDARDISED APPLICATION RESPONSE
    # ==============================================

    return {

        "status": "success",

        "household_id": household_id,

        "forecast_date": forecast_date,

        "dataset_split": split,

        "model": model,

        "tariff_type": cost_result["tariff_type"],

        "currency": "GBP",

        "includes_standing_charge": False,

        "predicted_daily_consumption_kwh": evidence[
            "predicted_daily_consumption_kwh"
        ],

        "predicted_daily_cost_gbp": evidence[
            "predicted_daily_cost_gbp"
        ],

        "daily_budget_gbp": evidence[
            "daily_budget_gbp"
        ],

        "number_of_recommendations": len(
            recommendations
        ),

        "recommendations": recommendations,

        "appliance_schedule": appliance_schedule,

        "classification_enabled": include_classification,

        "classification": classification_result,

        "evidence": evidence,

        "reasoning": reasoning_result

    }


# ==================================================
# 4. DISPLAY RECOMMENDATION RESULTS
# ==================================================

def print_recommendations(result):

    print("\nHOUSEHOLD ENERGY RECOMMENDATIONS")
    print("=" * 70)

    print("Household:", result["household_id"])

    print("Forecast date:", result["forecast_date"])

    print("Model:", result["model"])

    print("Tariff:", result["tariff_type"])

    print(
        "Predicted consumption:",
        round(
            result["predicted_daily_consumption_kwh"],
            4
        ),
        "kWh"
    )

    print(
        f"Predicted cost: "
        f"£{result['predicted_daily_cost_gbp']:.4f}"
    )

    print(
        "Daily budget:",
        result["daily_budget_gbp"]
    )

    if result.get("classification_enabled"):
        classification = result["evidence"]["classification"]
        print("\nCLASSIFICATION AND MODEL AGREEMENT")
        print("-" * 70)
        print("Class distribution:", classification["class_distribution"])
        print("HIGH during HIGH tariff:", classification["classification_high_tariff_intervals"])
        print("Agreed HIGH intervals:", classification["high_agreement_intervals"])
        print("HIGH disagreement intervals:", classification["high_disagreement_intervals"])
        print(f"Overall category agreement: {classification['model_agreement_percent']:.2f}%")

    print("\nRECOMMENDATIONS")
    print("-" * 70)

    for index, recommendation in enumerate(
        result["recommendations"], start=1
    ):

        print(

            f"\n{index}. "

            f"[{recommendation['severity'].upper()}] "

            f"{recommendation['title']}"

        )

        print(recommendation["message"])

    print("\nREASONING SUMMARY")
    print("-" * 70)

    reasoning = result["reasoning"]

    print(
        "Rules fired:",
        reasoning["number_of_rules_fired"]
    )

    print(
        "Iterations:",
        reasoning["iterations"]
    )

    print(
        "Activated rules:",
        reasoning["rules_fired"]
    )

    print(
        "Total recommendations:",
        result["number_of_recommendations"]
    )

    schedule = result["appliance_schedule"]

    if schedule is not None:

        print("\nAPPLIANCE OPTIMISATION")
        print("-" * 70)

        print(
            "Original start:",
            schedule["original_schedule"]["start_time"]
        )

        print(
            "Optimised start:",
            schedule["optimised_schedule"]["start_time"]
        )

        print(
            f"Potential appliance saving: "
            f"£{schedule['potential_saving_gbp']:.4f}"
        )


# ==================================================
# 5. LOCAL INTEGRATION TESTING
# ==================================================

if __name__ == "__main__":

    print("SMARTENERGYAI INTELLIGENT ENERGY MANAGEMENT")
    print("=" * 70)

    # SCENARIO 1: Constant Time-of-Use tariff

    print("\nSCENARIO 1: CONSTANT ToU TARIFF")

    result = generate_recommendations(

        household_id="MAC000048",

        forecast_date="2013-11-08",

        model="cnn",

        daily_budget_gbp=0.50

    )

    print_recommendations(result)

    assert "budget_status_acceptable" in (
        result["reasoning"]["inferred_facts"]
    )

    # SCENARIO 2: Standard tariff and exceeded budget

    print("\nSCENARIO 2: STANDARD TARIFF")

    result = generate_recommendations(

        household_id="MAC000260",

        forecast_date="2013-11-08",

        model="random_forest",

        daily_budget_gbp=1.00

    )

    print_recommendations(result)

    assert "recommend_consumption_reduction" in (
        result["reasoning"]["inferred_facts"]
    )

    # SCENARIO 3: Variable tariff with appliance

    print("\nSCENARIO 3: INTELLIGENT RESCHEDULING")

    result = generate_recommendations(

        household_id="MAC000048",

        forecast_date="2013-11-14",

        model="random_forest",

        daily_budget_gbp=2.00,

        flexible_appliance_available=True,

        appliance={

            "appliance_name": "Washing Machine",

            "energy_kwh": 1.0,

            "duration_intervals": 2,

            "original_start": 10,

            "earliest_start": 0,

            "latest_finish": 48

        }

    )

    print_recommendations(result)

    assert "R07" in (
        result["reasoning"]["rules_fired"]
    )

    assert "recommend_appliance_rescheduling" in (
        result["reasoning"]["inferred_facts"]
    )

    # Check that each inferred classification conclusion appears as a
    # recommendation and that the aligned interval evidence is complete.
    assert result["classification_enabled"] is True
    classification = result["evidence"]["classification"]
    assert len(result["classification"]["intervals"]) == 48
    assert len(classification["interval_comparison"]) == 48
    assert classification["total_agreement_intervals"] + classification["total_disagreement_intervals"] == 48
    expected = CLASSIFICATION_RECOMMENDATION_FACTS.intersection(
        result["reasoning"]["inferred_facts"]
    )
    actual = {item["fact"] for item in result["recommendations"]}
    assert expected == CLASSIFICATION_RECOMMENDATION_FACTS.intersection(actual)
    # Expected conclusions for the current 50-household historical example.
    assert {
        "relative_consumption_warning",
        "classification_based_cost_risk",
        "multi_model_high_consumption_agreement",
        "multi_model_prediction_uncertainty"
    }.issubset(expected)
    assert "predicted_low_usage_during_high_tariff" not in expected
    json.dumps(result, allow_nan=False)
    print("\nClassification recommendation assertions passed.")

    # SCENARIO 4: Restricted operating hours

    print("\nSCENARIO 4: RESTRICTED APPLIANCE HOURS")

    result = generate_recommendations(

        household_id="MAC000048",

        forecast_date="2013-11-14",

        model="random_forest",

        daily_budget_gbp=2.00,

        flexible_appliance_available=True,

        appliance={

            "appliance_name": "Washing Machine",

            "energy_kwh": 1.0,

            "duration_intervals": 2,

            "original_start": 10,

            "earliest_start": 10,

            "latest_finish": 12

        }

    )

    print_recommendations(result)

    assert "R07" not in (
        result["reasoning"]["rules_fired"]
    )

    assert result["appliance_schedule"][
        "potential_saving_gbp"
    ] == 0

    # SCENARIO 5: Backward-compatible forecast-only reasoning
    print("\nSCENARIO 5: CLASSIFICATION DISABLED")
    result = generate_recommendations(
        household_id="MAC000048",
        forecast_date="2013-11-08",
        model="cnn",
        daily_budget_gbp=0.50,
        include_classification=False
    )
    assert result["classification"] is None
    assert result["classification_enabled"] is False
    assert "classification" not in result["evidence"]
    assert not CLASSIFICATION_RECOMMENDATION_FACTS.intersection(
        result["reasoning"]["inferred_facts"]
    )
    assert "budget_status_acceptable" in result["reasoning"]["inferred_facts"]
    json.dumps(result, allow_nan=False)
    print("Forecast-only compatibility assertions passed.")

    # SCENARIO 6: Positive condition for R18, using synthetic facts.
    # This tests rule logic, not classifier performance on real data.
    print("\nSCENARIO 6: LOW CLASSIFICATION DURING HIGH TARIFF (SYNTHETIC)")
    rule_result = evaluate_energy_rules({
        "relative_low_during_high_tariff", "high_tariff_exists"
    })
    assert "R18" in rule_result["rules_fired"]
    assert "predicted_low_usage_during_high_tariff" in rule_result["inferred_facts"]
    print("R18 positive-condition assertion passed.")

    print("\nAll integration assertions passed.")

    print("\nRecommendation service completed successfully.")
