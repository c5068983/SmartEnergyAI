from services.cost_service import estimate_household_cost

from services.appliance_service import (
    optimise_appliance_schedule
)

from reasoning.facts import generate_facts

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
    appliance=None
):
    """
    Generate intelligent energy management
    recommendations using forecasting services,
    appliance optimisation and Forward Chaining.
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

    print("\nAll integration assertions passed.")

    print("\nRecommendation service completed successfully.")