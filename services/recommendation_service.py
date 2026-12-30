import json
from services.cost_service import estimate_household_cost
from services.classification_service import classify_household

from reasoning.knowledge_base import generate_facts, add_classification_facts, evaluate_energy_rules


# Appliance scheduling and tariff optimisation.
import math
import numpy as np
from services.cost_service import get_tariff_schedule

WINDOW_SIZE = 48


# 1. CONVERT INTERVAL INDEX TO TIME
def interval_to_time(interval):
    if interval == 48:
        return "24:00"
    hour = interval // 2
    minute = (interval % 2) * 30
    return f"{hour:02d}:{minute:02d}"


# 2. VALIDATE APPLIANCE REQUIREMENTS
def validate_appliance(appliance_name, energy_kwh, duration_intervals, original_start, earliest_start, latest_finish):
    if not isinstance(appliance_name, str):
        raise ValueError("Appliance name must be a string.")
    if not appliance_name.strip():
        raise ValueError("Appliance name cannot be empty.")
    energy_kwh = float(energy_kwh)
    if not math.isfinite(energy_kwh) or energy_kwh <= 0:
        raise ValueError("Appliance energy must be positive and finite.")
    integer_values = [duration_intervals, original_start, earliest_start, latest_finish]
    if any(type(value) is not int for value in integer_values):
        raise ValueError("Scheduling intervals must be integers.")
    if not 1 <= duration_intervals <= WINDOW_SIZE:
        raise ValueError("Invalid appliance duration.")
    if not 0 <= earliest_start < latest_finish <= WINDOW_SIZE:
        raise ValueError("Invalid permitted operating hours.")
    if original_start < earliest_start:
        raise ValueError("Original start is outside permitted hours.")
    if original_start + duration_intervals > latest_finish:
        raise ValueError("Original appliance cycle exceeds permitted hours.")
    return energy_kwh


# 3. CALCULATE APPLIANCE OPERATING COST
def calculate_appliance_cost(prices, start_interval, duration_intervals, energy_kwh):
    """
    Assume appliance energy is distributed uniformly
    throughout its operating cycle.
    """
    energy_per_interval = energy_kwh / duration_intervals
    end_interval = start_interval + duration_intervals
    selected_prices = prices[start_interval:end_interval]
    return float(np.sum(selected_prices * energy_per_interval))


# 4. FORMAT AN APPLIANCE SCHEDULE
def create_schedule(start_interval, duration_intervals, cost):
    end_interval = start_interval + duration_intervals
    return {
        "start_interval": start_interval,
        "end_interval": end_interval,
        "start_time": interval_to_time(start_interval),
        "end_time": interval_to_time(end_interval),
        "duration_minutes": (duration_intervals * 30),
        "cost_gbp": float(cost),
    }


# 5. FIND THE CHEAPEST FEASIBLE SCHEDULE
def optimise_appliance_schedule(
    household_id,
    forecast_date,
    appliance_name,
    energy_kwh,
    duration_intervals,
    original_start,
    earliest_start=0,
    latest_finish=48,
    split="test",
):
    """
    Find the cheapest uninterrupted appliance cycle
    within the user's permitted operating hours.
    All interval indices are based on midnight GMT.
    """
    energy_kwh = validate_appliance(
        appliance_name, energy_kwh, duration_intervals, original_start, earliest_start, latest_finish
    )
    tariff = get_tariff_schedule(household_id, forecast_date, split=split)
    prices = np.asarray(tariff["prices"], dtype=np.float64)
    if prices.shape != (WINDOW_SIZE,):
        raise ValueError("Exactly 48 tariff prices are required.")
    if not np.isfinite(prices).all() or np.any(prices < 0):
        raise ValueError("Invalid tariff prices.")
    # Original operating cost
    original_cost = calculate_appliance_cost(prices, original_start, duration_intervals, energy_kwh)
    candidates = []
    # Evaluate all feasible consecutive intervals
    last_possible_start = latest_finish - duration_intervals
    for start in range(earliest_start, last_possible_start + 1):
        cost = calculate_appliance_cost(prices, start, duration_intervals, energy_kwh)
        candidates.append({"start_interval": start, "cost_gbp": cost})
    # Select minimum cost.
    # Prefer the smallest schedule change on ties.
    best = min(
        candidates,
        key=lambda candidate: (
            candidate["cost_gbp"],
            abs(candidate["start_interval"] - original_start),
            candidate["start_interval"],
        ),
    )
    savings = original_cost - best["cost_gbp"]
    has_savings = savings > 1e-9
    # Keep the original schedule if no meaningful
    # saving is available.
    if not has_savings:
        best = {"start_interval": original_start, "cost_gbp": original_cost}
        savings = 0.0
    savings_percent = savings / original_cost * 100 if original_cost > 0 else 0.0
    return {
        "status": "success",
        "household_id": household_id,
        "forecast_date": forecast_date,
        "dataset_split": split,
        "tariff_type": tariff["tariff_type"],
        "appliance_name": appliance_name,
        "energy_kwh": energy_kwh,
        "duration_minutes": duration_intervals * 30,
        "time_zone": "GMT",
        "permitted_operating_hours": {
            "earliest_start": interval_to_time(earliest_start),
            "latest_finish": interval_to_time(latest_finish),
        },
        "original_schedule": create_schedule(original_start, duration_intervals, original_cost),
        "optimised_schedule": create_schedule(best["start_interval"], duration_intervals, best["cost_gbp"]),
        "evaluated_schedules": len(candidates),
        "potential_saving_gbp": float(savings),
        "potential_saving_pence": float(savings * 100),
        "potential_saving_percent": float(savings_percent),
        "feasible_alternative_schedule": bool(has_savings),
        "assumption": ("Uniform appliance energy consumption throughout an uninterrupted cycle."),
    }


# 6. PRINT SCHEDULING RESULTS
def print_schedule(result):
    """Display the appliance scheduling outcome."""
    original = result["original_schedule"]
    optimised = result["optimised_schedule"]
    print(result["household_id"], result["forecast_date"], result["tariff_type"])
    print(f"{original['start_time']} -> {optimised['start_time']}")
    print(f"Potential saving: £{result['potential_saving_gbp']:.4f}")


# 7. LOCAL TESTING


def validate_appliance_scenarios():
    """Validate variable tariffs, flat tariffs and restricted hours."""
    prices = np.asarray(get_tariff_schedule("MAC000048", "2013-11-14")["prices"])
    start = int(np.argmax(prices[:-1] + prices[1:]))

    # Household, date, original start and permitted operating hours.
    scenarios = [
        ("MAC000048", "2013-11-14", start, 0, 48),
        ("MAC000260", "2013-11-08", 20, 0, 48),
        ("MAC000048", "2013-11-14", start, start, start + 2),
    ]

    for index, (household, date, original, earliest, latest) in enumerate(scenarios):
        result = optimise_appliance_schedule(household, date, "Washing Machine", 1.0, 2, original, earliest, latest)
        print_schedule(result)

        if index == 0:
            assert result["potential_saving_gbp"] > 0
            assert result["feasible_alternative_schedule"]
        else:
            assert result["potential_saving_gbp"] == 0
            assert not result["feasible_alternative_schedule"]

    print("All three appliance scenarios passed.")


# Define recommendation messages for inferred energy-management facts.
RECOMMENDATIONS = {
    "consumption_warning": {
        "category": "consumption",
        "severity": "warning",
        "title": "High consumption expected",
        "message": "Review predicted high-consumption intervals.",
    },
    "high_price_warning": {
        "category": "tariff",
        "severity": "warning",
        "title": "High electricity prices",
        "message": "High-price electricity intervals are scheduled for the selected day.",
    },
    "high_cost_risk": {
        "category": "cost",
        "severity": "warning",
        "title": "High-cost risk",
        "message": "High predicted consumption coincides with expensive electricity prices.",
    },
    "budget_warning": {
        "category": "budget",
        "severity": "warning",
        "title": "Daily budget exceeded",
        "message": "Estimated electricity charges exceed your specified daily budget.",
    },
    "budget_status_acceptable": {
        "category": "budget",
        "severity": "success",
        "title": "Within daily budget",
        "message": "Estimated electricity charges are within your specified budget.",
    },
    "no_tariff_shifting_benefit": {
        "category": "tariff",
        "severity": "info",
        "title": "Constant electricity prices",
        "message": "Rescheduling the same energy usage will not reduce tariff-based costs today.",
    },
    "recommend_consumption_reduction": {
        "category": "consumption",
        "severity": "info",
        "title": "Review discretionary consumption",
        "message": "Consider reducing non-essential electricity consumption where practical.",
    },
    "recommend_consumption_review": {
        "category": "consumption",
        "severity": "info",
        "title": "Review consumption patterns",
        "message": "Identify discretionary electricity usage during predicted high-consumption periods.",
    },
    "load_shifting_opportunity": {
        "category": "appliance",
        "severity": "info",
        "title": "Potential load-shifting opportunity",
        "message": "Cheaper electricity periods are available for potentially flexible consumption.",
    },
    "prioritise_cost_reduction": {
        "category": "cost",
        "severity": "warning",
        "title": "Prioritise cost reduction",
        "message": "The estimated cost exceeds the budget and cheaper tariff periods are available.",
    },
    "assess_appliance_schedule": {
        "category": "appliance",
        "severity": "info",
        "title": "Appliance scheduling assessment",
        "message": "Provide appliance energy requirements, duration and permitted operating hours.",
    },
}

# Classification-based conclusions associated with rules R16-R20.
CLASSIFICATION_RECOMMENDATION_FACTS = frozenset(
    {
        "relative_consumption_warning",
        "classification_based_cost_risk",
        "predicted_low_usage_during_high_tariff",
        "multi_model_high_consumption_agreement",
        "multi_model_prediction_uncertainty",
    }
)


# Convert classification conclusions into evidence-based recommendations.
def build_classification_recommendations(inferred_facts, evidence):
    """Translate inferred classification facts into evidence-based messages."""
    active = CLASSIFICATION_RECOMMENDATION_FACTS.intersection(inferred_facts)
    if not active:
        return []
    classification = evidence["classification"]
    model_names = {"cnn": "CNN", "random_forest": "Random Forest", "baseline": "Persistence baseline"}
    forecast_model = model_names[classification["forecasting_model"]]
    thresholds = classification["class_thresholds"]
    upper = thresholds["upper_threshold_kwh"]
    recommendations = []

    def add(fact, category, severity, title, message, times):
        if fact in active:
            recommendations.append(
                {
                    "fact": fact,
                    "category": category,
                    "severity": severity,
                    "title": title,
                    "message": message,
                    "affected_times_gmt": list(times),
                }
            )

    add(
        "relative_consumption_warning",
        "consumption",
        "warning",
        "Relatively high consumption predicted",
        f"Gradient Boosting predicts HIGH consumption during {classification['classification_high_intervals']} half-hour intervals (HIGH starts at approximately {upper:.3f} kWh per interval). This is a training-derived category, not an abnormal-use or safety warning. Review discretionary usage where practical.",
        classification["classification_high_times"],
    )
    add(
        "classification_based_cost_risk",
        "cost",
        "warning",
        "Classification-based cost risk",
        f"{classification['classification_high_tariff_intervals']} predicted HIGH consumption intervals overlap with HIGH electricity tariffs. Consider reviewing flexible electricity usage during these periods. Actual costs and savings may differ from estimates.",
        classification["classification_high_tariff_times"],
    )
    add(
        "predicted_low_usage_during_high_tariff",
        "tariff",
        "info",
        "Predicted LOW usage during high prices",
        f"Gradient Boosting predicts LOW consumption during {classification['classification_low_high_tariff_intervals']} HIGH-tariff intervals. This does not guarantee low actual usage or savings, and is not a recommendation to increase consumption.",
        classification["classification_low_high_tariff_times"],
    )
    add(
        "multi_model_high_consumption_agreement",
        "model_agreement",
        "info",
        "Multi-model HIGH consumption agreement",
        f"{forecast_model} and Gradient Boosting both predict HIGH consumption during {classification['high_agreement_intervals']} intervals. Their agreement supports reviewing those periods but does not guarantee that either model is correct.",
        classification["high_agreement_times"],
    )
    add(
        "multi_model_prediction_uncertainty",
        "model_agreement",
        "warning",
        "Multi-model prediction uncertainty",
        f"{forecast_model} and Gradient Boosting disagree on whether consumption is HIGH during {classification['high_disagreement_intervals']} intervals. Overall category agreement is {classification['model_agreement_percent']:.2f}%. Agreement is not a measured accuracy or probability of correctness. Interpret forecasts cautiously before making decisions.",
        classification["high_disagreement_times"],
    )
    return recommendations


# Combine numerical, tariff, appliance and classification recommendations.
def build_recommendations(reasoning_result, evidence, appliance_schedule=None):
    recommendations = []
    inferred_facts = set(reasoning_result["inferred_facts"])
    for fact, definition in RECOMMENDATIONS.items():
        if fact not in inferred_facts:
            continue
        if fact == "assess_appliance_schedule" and appliance_schedule is not None:
            continue
        recommendations.append({"fact": fact, **definition})
    if "explain_potential_tariff_savings" in inferred_facts:
        difference = evidence["price_difference_gbp_per_kwh"]
        recommendations.append(
            {
                "fact": "explain_potential_tariff_savings",
                "category": "tariff",
                "severity": "info",
                "title": "Potential tariff savings",
                "message": f"The difference between the highest and lowest electricity price is £{difference:.4f} per kWh. Actual savings depend on feasible flexible appliance usage.",
            }
        )
    if "recommend_appliance_rescheduling" in inferred_facts and appliance_schedule is not None:
        original = appliance_schedule["original_schedule"]
        optimised = appliance_schedule["optimised_schedule"]
        savings = appliance_schedule["potential_saving_gbp"]
        appliance_name = appliance_schedule["appliance_name"]
        recommendations.append(
            {
                "fact": "recommend_appliance_rescheduling",
                "category": "appliance",
                "severity": "success",
                "title": f"Reschedule {appliance_name}",
                "message": f"Consider moving the appliance cycle from {original['start_time']} to {optimised['start_time']} GMT, subject to safe operation. Estimated appliance saving: £{savings:.4f} per cycle.",
            }
        )
    if appliance_schedule is not None and (not appliance_schedule["feasible_alternative_schedule"]):
        recommendations.append(
            {
                "fact": "no_cheaper_appliance_schedule",
                "category": "appliance",
                "severity": "info",
                "title": "Retain original appliance schedule",
                "message": "No cheaper alternative was found within the permitted operating hours.",
            }
        )
    recommendations.extend(build_classification_recommendations(inferred_facts, evidence))
    priority = {"warning": 0, "success": 1, "info": 2}
    recommendations.sort(key=lambda item: priority[item["severity"]])
    return recommendations


# Main recommendation interface used by the application backend.
def generate_recommendations(
    household_id,
    forecast_date,
    model="cnn",
    split="test",
    daily_budget_gbp=None,
    flexible_appliance_available=False,
    appliance=None,
    include_classification=True,
):
    """
    Generate intelligent energy management
    recommendations using forecasting services,
    appliance optimisation and Forward Chaining.

    Classification is enabled by default. Set include_classification=False
    to run the original numerical-forecast-only reasoning path.
    """
    if model not in ("cnn", "random_forest", "baseline"):
        raise ValueError("Select cnn, random_forest or baseline.")
    if not isinstance(flexible_appliance_available, bool):
        raise ValueError("Flexible appliance availability must be True or False.")
    if not isinstance(include_classification, bool):
        raise ValueError("include_classification must be True or False.")

    # Estimate daily electricity consumption and tariff-based costs.
    cost_result = estimate_household_cost(household_id, forecast_date, model=model, split=split)

    # Generate initial facts from forecasts, tariffs and budget information.
    fact_result = generate_facts(
        cost_result,
        model=model,
        daily_budget_gbp=daily_budget_gbp,
        flexible_appliance_available=flexible_appliance_available,
    )

    # Optionally enrich facts using Gradient Boosting classification.
    classification_result = None
    if include_classification:
        classification_result = classify_household(household_id=household_id, forecast_date=forecast_date, split=split)
        fact_result = add_classification_facts(fact_result, cost_result, classification_result, model=model)

    # Prepare the initial facts and supporting evidence for reasoning.
    initial_facts = set(fact_result["initial_facts"])
    evidence = fact_result["evidence"]

    # Validate appliance requirements and assess feasible operating schedules.
    appliance_schedule = None
    if appliance is not None:
        if not isinstance(appliance, dict):
            raise ValueError("Appliance details must be a dictionary.")
        if not flexible_appliance_available:
            raise ValueError("Confirm that the appliance is flexible before requesting rescheduling.")
        required_fields = {"appliance_name", "energy_kwh", "duration_intervals", "original_start"}
        optional_fields = {"earliest_start", "latest_finish"}
        if not required_fields.issubset(appliance):
            raise ValueError("Required appliance details are missing.")
        if set(appliance) - (required_fields | optional_fields):
            raise ValueError("Unsupported appliance parameters.")

        # Find a cheaper appliance schedule within permitted operating hours.
        appliance_schedule = optimise_appliance_schedule(
            household_id=household_id, forecast_date=forecast_date, split=split, **appliance
        )
        if appliance_schedule["feasible_alternative_schedule"]:
            initial_facts.add("feasible_alternative_schedule")
        evidence["appliance_schedule"] = appliance_schedule

    # Execute forward chaining using the available facts.
    reasoning_result = evaluate_energy_rules(initial_facts)

    # Translate inferred conclusions into user-facing recommendations.
    recommendations = build_recommendations(reasoning_result, evidence, appliance_schedule)
    return {
        "status": "success",
        "household_id": household_id,
        "forecast_date": forecast_date,
        "dataset_split": split,
        "model": model,
        "tariff_type": cost_result["tariff_type"],
        "currency": "GBP",
        "includes_standing_charge": False,
        "predicted_daily_consumption_kwh": evidence["predicted_daily_consumption_kwh"],
        "predicted_daily_cost_gbp": evidence["predicted_daily_cost_gbp"],
        "daily_budget_gbp": evidence["daily_budget_gbp"],
        "number_of_recommendations": len(recommendations),
        "recommendations": recommendations,
        "appliance_schedule": appliance_schedule,
        "classification_enabled": include_classification,
        "classification": classification_result,
        "evidence": evidence,
        "reasoning": reasoning_result,
    }


# Display recommendation results for local command-line validation.
def print_recommendations(result):
    """Display the essential recommendation and reasoning results."""
    print(result["household_id"], result["forecast_date"], result["model"])
    print(f"Predicted cost: £{result['predicted_daily_cost_gbp']:.4f}")

    for recommendation in result["recommendations"]:
        print(recommendation["title"], "-", recommendation["message"])

    print("Rules fired:", result["reasoning"]["rules_fired"])

    if result["appliance_schedule"] is not None:
        print_schedule(result["appliance_schedule"])


# Run integration scenarios covering the main recommendation features.
if __name__ == "__main__":
    validate_appliance_scenarios()

    appliance_parameters = {
        "appliance_name": "Washing Machine",
        "energy_kwh": 1.0,
        "duration_intervals": 2,
        "original_start": 10,
    }
    print("SMARTENERGYAI INTELLIGENT ENERGY MANAGEMENT")
    print("=" * 70)
    print("\nSCENARIO 1: CONSTANT ToU TARIFF")
    result = generate_recommendations(
        household_id="MAC000048", forecast_date="2013-11-08", model="cnn", daily_budget_gbp=0.5
    )
    print_recommendations(result)
    assert "budget_status_acceptable" in result["reasoning"]["inferred_facts"]
    print("\nSCENARIO 2: STANDARD TARIFF")
    result = generate_recommendations(
        household_id="MAC000260", forecast_date="2013-11-08", model="random_forest", daily_budget_gbp=1.0
    )
    print_recommendations(result)
    assert "recommend_consumption_reduction" in result["reasoning"]["inferred_facts"]
    print("\nSCENARIO 3: INTELLIGENT RESCHEDULING")
    result = generate_recommendations(
        household_id="MAC000048",
        forecast_date="2013-11-14",
        model="random_forest",
        daily_budget_gbp=2.0,
        flexible_appliance_available=True,
        appliance={
            **appliance_parameters,
            "earliest_start": 0,
            "latest_finish": 48,
        },
    )
    print_recommendations(result)
    assert "R07" in result["reasoning"]["rules_fired"]
    assert "recommend_appliance_rescheduling" in result["reasoning"]["inferred_facts"]
    assert result["classification_enabled"] is True
    classification = result["evidence"]["classification"]
    assert len(result["classification"]["intervals"]) == 48
    assert len(classification["interval_comparison"]) == 48
    assert classification["total_agreement_intervals"] + classification["total_disagreement_intervals"] == 48
    expected = CLASSIFICATION_RECOMMENDATION_FACTS.intersection(result["reasoning"]["inferred_facts"])
    actual = {item["fact"] for item in result["recommendations"]}
    assert expected == CLASSIFICATION_RECOMMENDATION_FACTS.intersection(actual)
    assert {
        "relative_consumption_warning",
        "classification_based_cost_risk",
        "multi_model_high_consumption_agreement",
        "multi_model_prediction_uncertainty",
    }.issubset(expected)
    assert "predicted_low_usage_during_high_tariff" not in expected
    json.dumps(result, allow_nan=False)
    print("\nClassification recommendation assertions passed.")
    print("\nSCENARIO 4: RESTRICTED APPLIANCE HOURS")
    result = generate_recommendations(
        household_id="MAC000048",
        forecast_date="2013-11-14",
        model="random_forest",
        daily_budget_gbp=2.0,
        flexible_appliance_available=True,
        appliance={
            **appliance_parameters,
            "earliest_start": 10,
            "latest_finish": 12,
        },
    )
    print_recommendations(result)
    assert "R07" not in result["reasoning"]["rules_fired"]
    assert result["appliance_schedule"]["potential_saving_gbp"] == 0
    print("\nSCENARIO 5: CLASSIFICATION DISABLED")
    result = generate_recommendations(
        household_id="MAC000048",
        forecast_date="2013-11-08",
        model="cnn",
        daily_budget_gbp=0.5,
        include_classification=False,
    )
    assert result["classification"] is None
    assert result["classification_enabled"] is False
    assert "classification" not in result["evidence"]
    assert not CLASSIFICATION_RECOMMENDATION_FACTS.intersection(result["reasoning"]["inferred_facts"])
    assert "budget_status_acceptable" in result["reasoning"]["inferred_facts"]
    json.dumps(result, allow_nan=False)
    print("Forecast-only compatibility assertions passed.")
    print("\nSCENARIO 6: LOW CLASSIFICATION DURING HIGH TARIFF (SYNTHETIC)")
    rule_result = evaluate_energy_rules({"relative_low_during_high_tariff", "high_tariff_exists"})
    assert "R18" in rule_result["rules_fired"]
    assert "predicted_low_usage_during_high_tariff" in rule_result["inferred_facts"]
    print("R18 positive-condition assertion passed.")
    print("\nAll integration assertions passed.")
    print("\nRecommendation service completed successfully.")
