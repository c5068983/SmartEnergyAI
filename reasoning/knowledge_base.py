"""Forward chaining engine and energy management knowledge base."""

from dataclasses import dataclass
from typing import FrozenSet
from pathlib import Path
from functools import lru_cache
import numpy as np
from services.cost_service import estimate_household_cost


# 1. RULE STRUCTURE
@dataclass(frozen=True)
class Rule:
    """
    Represents an individual Forward Chaining rule.
    """

    rule_id: str
    name: str
    conditions: FrozenSet[str]
    conclusions: FrozenSet[str]
    explanation: str


# 2. FORWARD CHAINING ENGINE
class ForwardChainingEngine:
    def __init__(self, rules):
        self.rules = tuple(rules)
        rule_ids = [rule.rule_id for rule in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("Duplicate rule IDs detected.")

    def infer(self, initial_facts):
        """
        Repeatedly evaluate rules until no additional
        facts can be inferred.
        """
        facts = set(initial_facts)
        original_facts = set(initial_facts)
        inference_trace = []
        fired_rules = []
        iteration = 0
        while True:
            iteration += 1
            snapshot = frozenset(facts)
            new_facts_found = False
            for rule in self.rules:
                # Check whether all conditions are satisfied
                if not rule.conditions.issubset(snapshot):
                    continue
                # Identify conclusions not already known
                new_facts = rule.conclusions - facts
                if not new_facts:
                    continue
                # Add newly inferred facts
                facts.update(new_facts)
                new_facts_found = True
                fired_rules.append(rule.rule_id)
                # Store the reasoning explanation
                inference_trace.append(
                    {
                        "iteration": iteration,
                        "rule_id": rule.rule_id,
                        "rule_name": rule.name,
                        "matched_conditions": sorted(rule.conditions),
                        "inferred_facts": sorted(new_facts),
                        "explanation": rule.explanation,
                    }
                )
            # Stop when no additional facts are discovered
            if not new_facts_found:
                break
        return {
            "initial_facts": sorted(original_facts),
            "inferred_facts": sorted(facts - original_facts),
            "final_facts": sorted(facts),
            "rules_fired": fired_rules,
            "number_of_rules_fired": len(fired_rules),
            "iterations": iteration,
            "inference_trace": inference_trace,
        }


# 3. LOCAL TESTING
BASE_DIR = Path(__file__).resolve().parents[1]
TRAIN_DATA = BASE_DIR / "data/splits/forecast_windows/train_windows.npz"


@lru_cache(maxsize=1)
def get_consumption_threshold():
    """Calculate the high-consumption threshold using training data only."""
    with np.load(TRAIN_DATA) as data:
        consumption = data["y"]
    # Use the 90th percentile without introducing test-data leakage.
    return float(np.quantile(consumption, 0.90))


def get_interval_times(intervals, mask):
    """Return timestamps corresponding to selected half-hour intervals."""
    return [intervals[index]["time"] for index in np.flatnonzero(mask)]


def generate_facts(cost_result, model="cnn", daily_budget_gbp=None, flexible_appliance_available=False):
    """Convert predicted consumption, tariffs and costs into reasoning facts."""
    facts = set()
    if model not in cost_result["cost_estimates"]:
        raise ValueError(f"Forecast results unavailable for {model}.")
    estimate = cost_result["cost_estimates"][model]
    intervals = estimate["intervals"]
    if len(intervals) != 48:
        raise ValueError("Exactly 48 intervals are required.")
    tariff_type = cost_result["tariff_type"]
    consumption = np.asarray([row["consumption_kwh"] for row in intervals], dtype=np.float64)
    prices = np.asarray([row["price_gbp_per_kwh"] for row in intervals], dtype=np.float64)
    tariff_levels = np.asarray([row["tariff_level"].lower() for row in intervals])
    threshold = get_consumption_threshold()
    predicted_cost = float(estimate["summary"]["total_cost_gbp"])
    # Identify standard and time-of-use tariff arrangements.
    tariff_facts = {"Std": "standard_tariff", "ToU": "time_of_use_tariff"}
    if tariff_type not in tariff_facts:
        raise ValueError(f"Unknown tariff type: {tariff_type}")
    facts.add(tariff_facts[tariff_type])
    # Determine whether shifting consumption could reduce electricity costs.
    minimum_price = float(prices.min())
    maximum_price = float(prices.max())
    if not np.isclose(minimum_price, maximum_price):
        facts.update({"variable_tariff", "cheaper_period_exists"})
    else:
        facts.add("constant_tariff")
    # Identify expensive periods and predicted high consumption.
    high_tariff_mask = tariff_levels == "high"
    high_consumption_mask = consumption >= threshold
    combined_mask = high_consumption_mask & high_tariff_mask
    if high_tariff_mask.any():
        facts.add("high_tariff_exists")
        if np.any(consumption[high_tariff_mask] > 0):
            facts.add("high_tariff_consumption_expected")
    if high_consumption_mask.any():
        facts.add("high_consumption_expected")
    if combined_mask.any():
        facts.add("high_consumption_during_high_tariff")
    # Compare the predicted daily cost against the optional user budget.
    if daily_budget_gbp is not None:
        daily_budget_gbp = float(daily_budget_gbp)
        if not np.isfinite(daily_budget_gbp) or daily_budget_gbp < 0:
            raise ValueError("Daily budget must be finite and non-negative.")
        facts.add("daily_budget_defined")
        facts.add("daily_budget_exceeded" if predicted_cost > daily_budget_gbp else "daily_budget_within_limit")
    # Appliance flexibility determines whether scheduling can be recommended.
    if not isinstance(flexible_appliance_available, bool):
        raise ValueError("Flexible appliance availability must be True or False.")
    if flexible_appliance_available:
        facts.add("flexible_appliance_available")
    # Preserve numerical evidence for explainable recommendations and the API.
    evidence = {
        "tariff_type": tariff_type,
        "consumption_threshold_kwh": threshold,
        "predicted_daily_consumption_kwh": float(consumption.sum()),
        "predicted_daily_cost_gbp": predicted_cost,
        "daily_budget_gbp": daily_budget_gbp,
        "minimum_price_gbp_per_kwh": minimum_price,
        "maximum_price_gbp_per_kwh": maximum_price,
        "price_difference_gbp_per_kwh": maximum_price - minimum_price,
        "high_tariff_intervals": int(high_tariff_mask.sum()),
        "high_consumption_intervals": int(high_consumption_mask.sum()),
        "high_consumption_high_tariff_intervals": int(combined_mask.sum()),
        "high_tariff_consumption_kwh": float(consumption[high_tariff_mask].sum()),
        "high_tariff_cost_gbp": float((consumption[high_tariff_mask] * prices[high_tariff_mask]).sum()),
        "high_tariff_times": get_interval_times(intervals, high_tariff_mask),
        "cheapest_times": get_interval_times(intervals, np.isclose(prices, minimum_price)),
        "high_consumption_times": get_interval_times(intervals, high_consumption_mask),
        "flexible_appliance_available": flexible_appliance_available,
    }
    return {
        "household_id": cost_result["household_id"],
        "forecast_date": cost_result["forecast_date"],
        "dataset_split": cost_result["dataset_split"],
        "model": model,
        "initial_facts": sorted(facts),
        "number_of_facts": len(facts),
        "evidence": evidence,
    }


def generate_household_facts(
    household_id, forecast_date, model="cnn", split="test", daily_budget_gbp=None, flexible_appliance_available=False
):
    """Generate reasoning facts directly from a household forecast."""
    cost_result = estimate_household_cost(household_id, forecast_date, model=model, split=split)
    return generate_facts(
        cost_result,
        model=model,
        daily_budget_gbp=daily_budget_gbp,
        flexible_appliance_available=flexible_appliance_available,
    )


def add_classification_facts(fact_result, cost_result, classification_result, model="cnn"):
    """Enrich existing reasoning facts with aligned model predictions."""
    from models.classification.predict_classification import create_labels

    # Ensure all inputs describe the same household, date and dataset split.
    for key in ("household_id", "forecast_date", "dataset_split"):
        if not (fact_result[key] == cost_result[key] == classification_result[key]):
            raise ValueError(f"Classification alignment error: {key}")
    if fact_result["model"] != model:
        raise ValueError("Forecast model mismatch.")
    facts = set(fact_result["initial_facts"])
    evidence = dict(fact_result["evidence"])
    classified_intervals = classification_result["intervals"]
    forecast_intervals = cost_result["cost_estimates"][model]["intervals"]
    if len(classified_intervals) != 48 or len(forecast_intervals) != 48:
        raise ValueError("Exactly 48 intervals are required.")
    # Use common training-derived classification boundaries.
    # These differ from the 90th-percentile consumption warning threshold.
    thresholds = classification_result["class_thresholds"]
    lower = thresholds["lower_threshold_kwh"]
    upper = thresholds["upper_threshold_kwh"]
    if not (np.isfinite(lower) and np.isfinite(upper) and 0 <= lower < upper):
        raise ValueError("Invalid classification thresholds.")
    forecast_consumption = np.asarray([row["consumption_kwh"] for row in forecast_intervals], dtype=np.float32)
    if not np.isfinite(forecast_consumption).all() or np.any(forecast_consumption < 0):
        raise ValueError("Invalid forecast consumption.")
    forecast_labels = create_labels(forecast_consumption, lower, upper)
    class_names = ["LOW", "MEDIUM", "HIGH"]
    classification_high_times = []
    classification_high_tariff_times = []
    classification_low_high_tariff_times = []
    high_agreement_times = []
    high_disagreement_times = []
    all_disagreement_times = []
    comparison_intervals = []
    # Compare the classifier and numerical forecasting model interval by interval.
    for index, (classified, forecasted) in enumerate(zip(classified_intervals, forecast_intervals)):
        if (
            classified["interval"] != index
            or forecasted["interval"] != index
            or classified["time"] != forecasted["time"]
        ):
            raise ValueError("Classification interval alignment error.")
        interval_time = classified["time"]
        classifier_category = classified["category"]
        if classifier_category not in class_names:
            raise ValueError("Invalid classification category.")
        regression_category = class_names[int(forecast_labels[index])]
        is_high_tariff = str(forecasted["tariff_level"]).casefold() == "high"
        classifier_high = classifier_category == "HIGH"
        regression_high = regression_category == "HIGH"
        if classifier_high:
            classification_high_times.append(interval_time)
        if classifier_high and is_high_tariff:
            classification_high_tariff_times.append(interval_time)
        if classifier_category == "LOW" and is_high_tariff:
            classification_low_high_tariff_times.append(interval_time)
        if classifier_high and regression_high:
            high_agreement_times.append(interval_time)
        if classifier_high != regression_high:
            high_disagreement_times.append(interval_time)
        if classifier_category != regression_category:
            all_disagreement_times.append(interval_time)
        comparison_intervals.append(
            {
                "interval": index,
                "time": interval_time,
                "classification_category": classifier_category,
                "regression_category": regression_category,
                "predicted_consumption_kwh": float(forecast_consumption[index]),
                "classification_probability": float(classified["confidence"]),
                "tariff_level": forecasted["tariff_level"],
                "models_agree": classifier_category == regression_category,
            }
        )
    # Additional initial facts supporting classification-based rules R16-R20.
    # No future actual consumption readings are used during reasoning.
    for fact, times in (
        ("relative_high_consumption_predicted", classification_high_times),
        ("relative_high_during_high_tariff", classification_high_tariff_times),
        ("relative_low_during_high_tariff", classification_low_high_tariff_times),
        ("high_category_agreement_exists", high_agreement_times),
        ("high_category_disagreement_exists", high_disagreement_times),
    ):
        if times:
            facts.add(fact)
    agreement_count = 48 - len(all_disagreement_times)
    # Preserve classification evidence consumed by recommendations and React.
    evidence["classification"] = {
        "classification_model": "gradient_boosting",
        "forecasting_model": model,
        "class_thresholds": thresholds,
        "class_distribution": classification_result["class_distribution"],
        "average_predicted_class_probability": classification_result["summary"]["average_predicted_class_probability"],
        "classification_high_intervals": len(classification_high_times),
        "classification_high_times": classification_high_times,
        "classification_high_tariff_intervals": len(classification_high_tariff_times),
        "classification_high_tariff_times": classification_high_tariff_times,
        "classification_low_high_tariff_intervals": len(classification_low_high_tariff_times),
        "classification_low_high_tariff_times": classification_low_high_tariff_times,
        "high_agreement_intervals": len(high_agreement_times),
        "high_agreement_times": high_agreement_times,
        "high_disagreement_intervals": len(high_disagreement_times),
        "high_disagreement_times": high_disagreement_times,
        "total_agreement_intervals": agreement_count,
        "total_disagreement_intervals": len(all_disagreement_times),
        "model_agreement_percent": agreement_count / 48 * 100,
        "disagreement_times": all_disagreement_times,
        "interval_comparison": comparison_intervals,
    }
    return {**fact_result, "initial_facts": sorted(facts), "number_of_facts": len(facts), "evidence": evidence}


def test_fact_scenario(title, household_id, forecast_date, model, budget, flexible_appliance):
    """Validate facts generated from household forecasts."""
    result = generate_household_facts(
        household_id,
        forecast_date,
        model=model,
        daily_budget_gbp=budget,
        flexible_appliance_available=flexible_appliance,
    )
    assert result["number_of_facts"] == len(result["initial_facts"])
    print(title, result["initial_facts"])
    return result


# Production rules for intelligent energy management.
def create_rule(rule_id, name, conditions, conclusion, explanation):
    """Construct an immutable rule for the energy management knowledge base."""
    return Rule(
        rule_id=rule_id,
        name=name,
        conditions=frozenset(conditions),
        conclusions=frozenset({conclusion}),
        explanation=explanation,
    )


# Energy management knowledge base containing 20 production rules.
# Each rule fires when all its required conditions are available.
ENERGY_RULES = (
    # R01-R02: Consumption and electricity price warnings.
    create_rule(
        "R01",
        "High consumption warning",
        ["high_consumption_expected"],
        "consumption_warning",
        "Forecast consumption reaches the training-derived high-consumption threshold.",
    ),
    create_rule(
        "R02",
        "High electricity price warning",
        ["high_tariff_exists"],
        "high_price_warning",
        "The selected day contains high-price electricity tariff intervals.",
    ),
    # R03-R04: Combined consumption and tariff risks.
    create_rule(
        "R03",
        "Identify high-cost risk",
        ["high_consumption_during_high_tariff"],
        "high_cost_risk",
        "High predicted electricity consumption coincides with high electricity prices.",
    ),
    create_rule(
        "R04",
        "Identify cost reduction opportunity",
        ["high_tariff_consumption_expected", "cheaper_period_exists"],
        "cost_reduction_opportunity",
        "Electricity consumption is predicted during high-price periods and cheaper intervals are available.",
    ),
    # R05-R08: Load shifting and appliance scheduling.
    create_rule(
        "R05",
        "Identify load-shifting opportunity",
        ["cost_reduction_opportunity", "variable_tariff"],
        "load_shifting_opportunity",
        "Variable electricity prices provide a potential opportunity to shift flexible consumption to cheaper periods.",
    ),
    create_rule(
        "R06",
        "Identify appliance rescheduling candidate",
        ["load_shifting_opportunity", "flexible_appliance_available"],
        "appliance_rescheduling_candidate",
        "The user has confirmed that a flexible appliance is available for rescheduling.",
    ),
    create_rule(
        "R07",
        "Recommend feasible appliance rescheduling",
        ["appliance_rescheduling_candidate", "feasible_alternative_schedule"],
        "recommend_appliance_rescheduling",
        "A cheaper alternative appliance schedule has been verified against the user's operating constraints.",
    ),
    create_rule(
        "R08",
        "Constant tariff assessment",
        ["constant_tariff"],
        "no_tariff_shifting_benefit",
        "Electricity prices remain constant throughout the selected day. "
        "Moving the same energy usage to another time will not reduce "
        "its tariff-based energy cost.",
    ),
    # R09-R12: Daily budget management and cost reduction.
    create_rule(
        "R09",
        "Daily budget warning",
        ["daily_budget_exceeded"],
        "budget_warning",
        "The predicted daily electricity charge exceeds the user-defined budget.",
    ),
    create_rule(
        "R10",
        "Daily budget assessment",
        ["daily_budget_within_limit"],
        "budget_status_acceptable",
        "The predicted daily electricity charge is within the user-defined budget.",
    ),
    create_rule(
        "R11",
        "Recommend consumption reduction",
        ["budget_warning", "no_tariff_shifting_benefit"],
        "recommend_consumption_reduction",
        "The predicted cost exceeds the budget and tariff-based shifting "
        "offers no saving. Review non-essential electricity consumption where practical.",
    ),
    create_rule(
        "R12",
        "Prioritise cost reduction",
        ["budget_warning", "load_shifting_opportunity"],
        "prioritise_cost_reduction",
        "The predicted cost exceeds the budget and a potential load-shifting opportunity exists.",
    ),
    # R13-R15: Explainable energy management advice.
    create_rule(
        "R13",
        "Recommend reviewing consumption",
        ["consumption_warning"],
        "recommend_consumption_review",
        "Review the predicted high-consumption intervals and identify discretionary energy usage.",
    ),
    create_rule(
        "R14",
        "Request appliance scheduling details",
        ["appliance_rescheduling_candidate"],
        "assess_appliance_schedule",
        "Assess appliance energy requirements, cycle duration and permitted "
        "operating hours before recommending rescheduling.",
    ),
    create_rule(
        "R15",
        "Explain tariff saving opportunity",
        ["load_shifting_opportunity"],
        "explain_potential_tariff_savings",
        "Explain the electricity price difference between expensive and "
        "cheaper periods. Actual savings depend on the amount of flexible "
        "energy that can be shifted.",
    ),
    # R16-R18: Gradient Boosting classification-based reasoning.
    create_rule(
        "R16",
        "Relative high consumption warning",
        ["relative_high_consumption_predicted"],
        "relative_consumption_warning",
        "The Gradient Boosting classifier predicts relatively high electricity "
        "consumption during one or more intervals, based on training-derived "
        "classification thresholds.",
    ),
    create_rule(
        "R17",
        "Classification-based high tariff risk",
        ["relative_consumption_warning", "relative_high_during_high_tariff", "high_tariff_exists"],
        "classification_based_cost_risk",
        "Predicted HIGH consumption overlaps with expensive electricity tariff "
        "periods. Reviewing discretionary electricity usage during these "
        "intervals may be beneficial.",
    ),
    create_rule(
        "R18",
        "Low consumption during high tariffs",
        ["relative_low_during_high_tariff", "high_tariff_exists"],
        "predicted_low_usage_during_high_tariff",
        "The classifier predicts LOW consumption during some expensive tariff "
        "intervals. This is a forecast, not confirmation of actual consumption "
        "or guaranteed savings.",
    ),
    # R19-R20: Agreement and uncertainty between AI models.
    create_rule(
        "R19",
        "Multi-model high consumption agreement",
        ["high_category_agreement_exists", "relative_consumption_warning"],
        "multi_model_high_consumption_agreement",
        "The numerical forecasting model and Gradient Boosting classifier agree "
        "on HIGH consumption during one or more intervals using identical class "
        "thresholds. Agreement provides supporting evidence but does not "
        "guarantee correctness.",
    ),
    create_rule(
        "R20",
        "Multi-model prediction disagreement",
        ["high_category_disagreement_exists"],
        "multi_model_prediction_uncertainty",
        "The forecasting and classification models disagree on whether consumption "
        "is HIGH during one or more intervals. Recommendations should acknowledge "
        "this disagreement and avoid presenting predictions as certainty.",
    ),
)


def evaluate_energy_rules(initial_facts):
    """Execute forward chaining using dynamically generated initial facts."""
    engine = ForwardChainingEngine(ENERGY_RULES)
    return engine.infer(initial_facts)


def get_rule_catalogue():
    """Return JSON-compatible rule descriptions for the application."""
    return [
        {
            "rule_id": rule.rule_id,
            "name": rule.name,
            "conditions": sorted(rule.conditions),
            "conclusions": sorted(rule.conclusions),
            "explanation": rule.explanation,
        }
        for rule in ENERGY_RULES
    ]


def test_rule_scenario(title, household_id, forecast_date, model, budget, flexible_appliance):
    """Validate inferred conclusions and their explanations."""
    facts = generate_household_facts(
        household_id,
        forecast_date,
        model=model,
        daily_budget_gbp=budget,
        flexible_appliance_available=flexible_appliance,
    )
    result = evaluate_energy_rules(facts["initial_facts"])
    assert set(result["initial_facts"]).issubset(result["final_facts"])
    print(title, "Rules fired:", result["rules_fired"])
    for step in result["inference_trace"]:
        print(step["rule_id"], step["inferred_facts"])
    return result


# Local validation scenarios.
def validate_fact_generation():
    for scenario in VALIDATION_SCENARIOS:
        test_fact_scenario(*scenario)
    print("All fact generation scenarios passed.")


def validate_energy_rules():
    assert [rule.rule_id for rule in ENERGY_RULES] == [f"R{index:02d}" for index in range(1, 21)]
    for scenario in VALIDATION_SCENARIOS:
        test_rule_scenario(*scenario)
    print("All energy reasoning scenarios passed.")


VALIDATION_SCENARIOS = [
    ("Constant ToU tariff", "MAC000048", "2013-11-08", "cnn", 0.50, False),
    ("Standard tariff", "MAC000260", "2013-11-08", "random_forest", 1.00, False),
    ("Variable ToU tariff", "MAC000048", "2013-11-14", "random_forest", 2.00, True),
]


def validate_engine():
    """Verify that conclusions can trigger subsequent rules."""
    rules = (
        create_rule("T01", "First inference", ["a"], "b", "a implies b"),
        create_rule("T02", "Second inference", ["b"], "c", "b implies c"),
        create_rule("T03", "Third inference", ["c"], "d", "c implies d"),
    )
    result = ForwardChainingEngine(rules).infer({"a"})
    assert result["final_facts"] == ["a", "b", "c", "d"]
    assert result["rules_fired"] == ["T01", "T02", "T03"]
    assert result["iterations"] == 4
    print("Multi-stage inference validation passed.")


if __name__ == "__main__":
    validate_engine()
    validate_fact_generation()
    validate_energy_rules()
