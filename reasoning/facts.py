from pathlib import Path
from functools import lru_cache

import numpy as np

from services.cost_service import estimate_household_cost


BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_DATA = (
    BASE_DIR
    / "data"
    / "splits"
    / "forecast_windows"
    / "train_windows.npz"
)


# ==================================================
# 1. HIGH-CONSUMPTION THRESHOLD
# ==================================================

@lru_cache(maxsize=1)
def get_consumption_threshold():
    """
    Calculate the high-consumption threshold
    using training data only.
    """

    with np.load(TRAIN_DATA) as data:

        consumption = data["y"]

    return float(
        np.quantile(consumption, 0.90)
    )


# ==================================================
# 2. GENERATE INITIAL FACTS
# ==================================================

def generate_facts(
    cost_result,
    model="cnn",
    daily_budget_gbp=None,
    flexible_appliance_available=False
):
    """
    Convert predicted consumption, tariff information
    and estimated costs into initial reasoning facts.
    """

    facts = set()

    evidence = {}

    if model not in cost_result["cost_estimates"]:

        raise ValueError(
            f"Forecast results unavailable for {model}."
        )

    estimate = cost_result["cost_estimates"][model]

    intervals = estimate["intervals"]

    if len(intervals) != 48:

        raise ValueError(
            "Exactly 48 intervals are required."
        )

    summary = estimate["summary"]

    tariff_type = cost_result["tariff_type"]

    consumption = np.asarray([

        interval["consumption_kwh"]

        for interval in intervals

    ], dtype=np.float64)

    prices = np.asarray([

        interval["price_gbp_per_kwh"]

        for interval in intervals

    ], dtype=np.float64)

    tariff_levels = np.asarray([

        interval["tariff_level"].lower()

        for interval in intervals

    ])

    threshold = get_consumption_threshold()

    predicted_cost = float(
        summary["total_cost_gbp"]
    )


    # ==================================================
    # 3. TARIFF TYPE FACTS
    # ==================================================

    if tariff_type == "Std":

        facts.add("standard_tariff")

    elif tariff_type == "ToU":

        facts.add("time_of_use_tariff")

    else:

        raise ValueError(
            f"Unknown tariff type: {tariff_type}"
        )


    # ==================================================
    # 4. PRICE VARIATION FACTS
    # ==================================================

    minimum_price = float(prices.min())

    maximum_price = float(prices.max())

    has_variation = not np.isclose(
        minimum_price,
        maximum_price
    )

    if has_variation:

        facts.add("variable_tariff")

        facts.add("cheaper_period_exists")

    else:

        facts.add("constant_tariff")


    # ==================================================
    # 5. HIGH-TARIFF FACTS
    # ==================================================

    high_tariff_mask = (
        tariff_levels == "high"
    )

    if high_tariff_mask.any():

        facts.add("high_tariff_exists")

        if np.any(
            consumption[high_tariff_mask] > 0
        ):

            facts.add(
                "high_tariff_consumption_expected"
            )


    # ==================================================
    # 6. HIGH-CONSUMPTION FACTS
    # ==================================================

    high_consumption_mask = (
        consumption >= threshold
    )

    if high_consumption_mask.any():

        facts.add(
            "high_consumption_expected"
        )

    combined_mask = (

        high_consumption_mask

        & high_tariff_mask

    )

    if combined_mask.any():

        facts.add(
            "high_consumption_during_high_tariff"
        )


    # ==================================================
    # 7. BUDGET FACTS
    # ==================================================

    if daily_budget_gbp is not None:

        daily_budget_gbp = float(
            daily_budget_gbp
        )

        if (
            not np.isfinite(daily_budget_gbp)
            or daily_budget_gbp < 0
        ):

            raise ValueError(
                "Daily budget must be finite "
                "and non-negative."
            )

        facts.add("daily_budget_defined")

        if predicted_cost > daily_budget_gbp:

            facts.add(
                "daily_budget_exceeded"
            )

        else:

            facts.add(
                "daily_budget_within_limit"
            )


    # ==================================================
    # 8. FLEXIBLE APPLIANCE FACTS
    # ==================================================

    if not isinstance(
        flexible_appliance_available, bool
    ):

        raise ValueError(
            "Flexible appliance availability "
            "must be True or False."
        )

    if flexible_appliance_available:

        facts.add(
            "flexible_appliance_available"
        )


    # ==================================================
    # 9. SUPPORTING NUMERICAL EVIDENCE
    # ==================================================

    evidence = {

        "tariff_type": tariff_type,

        "consumption_threshold_kwh": threshold,

        "predicted_daily_consumption_kwh": float(
            consumption.sum()
        ),

        "predicted_daily_cost_gbp": predicted_cost,

        "daily_budget_gbp": daily_budget_gbp,

        "minimum_price_gbp_per_kwh": minimum_price,

        "maximum_price_gbp_per_kwh": maximum_price,

        "price_difference_gbp_per_kwh": (
            maximum_price - minimum_price
        ),

        "high_tariff_intervals": int(
            high_tariff_mask.sum()
        ),

        "high_consumption_intervals": int(
            high_consumption_mask.sum()
        ),

        "high_consumption_high_tariff_intervals": int(
            combined_mask.sum()
        ),

        "high_tariff_consumption_kwh": float(
            consumption[high_tariff_mask].sum()
        ),

        "high_tariff_cost_gbp": float(
            (
                consumption[high_tariff_mask]
                * prices[high_tariff_mask]
            ).sum()
        ),

        "high_tariff_times": [

            intervals[index]["time"]

            for index in np.flatnonzero(
                high_tariff_mask
            )

        ],

        "cheapest_times": [

            intervals[index]["time"]

            for index in np.flatnonzero(
                np.isclose(prices, minimum_price)
            )

        ],

        "high_consumption_times": [

            intervals[index]["time"]

            for index in np.flatnonzero(
                high_consumption_mask
            )

        ],

        "flexible_appliance_available": (
            flexible_appliance_available
        )

    }


    # ==================================================
    # 10. STANDARDISED FACT RESPONSE
    # ==================================================

    return {

        "household_id": cost_result["household_id"],

        "forecast_date": cost_result["forecast_date"],

        "dataset_split": cost_result["dataset_split"],

        "model": model,

        "initial_facts": sorted(facts),

        "number_of_facts": len(facts),

        "evidence": evidence

    }


# ==================================================
# 11. HOUSEHOLD FACT GENERATION INTERFACE
# ==================================================

def generate_household_facts(
    household_id,
    forecast_date,
    model="cnn",
    split="test",
    daily_budget_gbp=None,
    flexible_appliance_available=False
):

    cost_result = estimate_household_cost(

        household_id,

        forecast_date,

        model=model,

        split=split

    )

    return generate_facts(

        cost_result,

        model=model,

        daily_budget_gbp=daily_budget_gbp,

        flexible_appliance_available=(
            flexible_appliance_available
        )

    )


# ==================================================
# 11A. CLASSIFICATION-BASED FACT GENERATION
# ==================================================

def add_classification_facts(
    fact_result,
    cost_result,
    classification_result,
    model="cnn"
):
    """Enrich existing reasoning facts with aligned model predictions."""
    from models.classification.prepare_classification import create_labels

    # All inputs must describe the same forecast.
    for key in ("household_id", "forecast_date", "dataset_split"):
        if not (
            fact_result[key] == cost_result[key] == classification_result[key]
        ):
            raise ValueError(f"Classification alignment error: {key}")

    if fact_result["model"] != model:
        raise ValueError("Forecast model mismatch.")

    facts = set(fact_result["initial_facts"])
    evidence = dict(fact_result["evidence"])

    classified_intervals = classification_result["intervals"]
    forecast_intervals = cost_result["cost_estimates"][model]["intervals"]

    if len(classified_intervals) != 48 or len(forecast_intervals) != 48:
        raise ValueError("Exactly 48 intervals are required.")

    # Compare categories using the same training-derived boundaries.
    # These are distinct from the existing 90th-percentile warning threshold.
    thresholds = classification_result["class_thresholds"]
    lower = thresholds["lower_threshold_kwh"]
    upper = thresholds["upper_threshold_kwh"]

    if not (np.isfinite(lower) and np.isfinite(upper) and 0 <= lower < upper):
        raise ValueError("Invalid classification thresholds.")

    forecast_consumption = np.asarray(
        [row["consumption_kwh"] for row in forecast_intervals],
        dtype=np.float32
    )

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

    for index, (classified, forecasted) in enumerate(
        zip(classified_intervals, forecast_intervals)
    ):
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

        comparison_intervals.append({
            "interval": index,
            "time": interval_time,
            "classification_category": classifier_category,
            "regression_category": regression_category,
            "predicted_consumption_kwh": float(forecast_consumption[index]),
            "classification_probability": float(classified["confidence"]),
            "tariff_level": forecasted["tariff_level"],
            "models_agree": classifier_category == regression_category
        })

    # Derive additional initial facts; no future actual readings are used.
    for fact, times in (
        ("relative_high_consumption_predicted", classification_high_times),
        ("relative_high_during_high_tariff", classification_high_tariff_times),
        ("relative_low_during_high_tariff", classification_low_high_tariff_times),
        ("high_category_agreement_exists", high_agreement_times),
        ("high_category_disagreement_exists", high_disagreement_times)
    ):
        if times:
            facts.add(fact)

    agreement_count = 48 - len(all_disagreement_times)

    evidence["classification"] = {
        "classification_model": "gradient_boosting",
        "forecasting_model": model,
        "class_thresholds": thresholds,
        "class_distribution": classification_result["class_distribution"],
        "average_predicted_class_probability": classification_result["summary"][
            "average_predicted_class_probability"
        ],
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
        "interval_comparison": comparison_intervals
    }

    return {
        **fact_result,
        "initial_facts": sorted(facts),
        "number_of_facts": len(facts),
        "evidence": evidence
    }


# ==================================================
# 12. LOCAL TESTING
# ==================================================

def test_scenario(
    title,
    household_id,
    forecast_date,
    model,
    budget,
    flexible_appliance
):

    result = generate_household_facts(

        household_id,

        forecast_date,

        model=model,

        daily_budget_gbp=budget,

        flexible_appliance_available=(
            flexible_appliance
        )

    )

    print(f"\n{title}")
    print("=" * 70)

    print("Household:", result["household_id"])

    print("Date:", result["forecast_date"])

    print("Model:", result["model"])

    evidence = result["evidence"]

    print(
        "Consumption threshold:",
        round(
            evidence["consumption_threshold_kwh"],
            4
        ),
        "kWh"
    )

    print(
        "Predicted consumption:",
        round(
            evidence["predicted_daily_consumption_kwh"],
            4
        ),
        "kWh"
    )

    print(
        f"Predicted daily cost: "
        f"£{evidence['predicted_daily_cost_gbp']:.4f}"
    )

    print(
        "Daily budget:",
        evidence["daily_budget_gbp"]
    )

    print(
        "High-tariff intervals:",
        evidence["high_tariff_intervals"]
    )

    print(
        "High-consumption intervals:",
        evidence["high_consumption_intervals"]
    )

    print("\nGENERATED INITIAL FACTS")
    print("-" * 70)

    for fact in result["initial_facts"]:

        print("-", fact)

    print(
        "\nTotal facts:",
        result["number_of_facts"]
    )


if __name__ == "__main__":

    print("SMARTENERGYAI DYNAMIC FACT GENERATION")
    print("=" * 70)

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

    print("\nDynamic fact generation completed.")
