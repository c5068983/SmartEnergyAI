import json
from collections import Counter
from itertools import groupby

import numpy as np
import pandas as pd
import pytest

from services import household_service
from services import tariff_service
from services import cost_service
from services import classification_service
from services import recommendation_service

from reasoning.rules import ENERGY_RULES


# ==================================================
# 1. CONFIGURATION
# ==================================================

SPLIT = "test"

MODELS = (
    "baseline",
    "random_forest",
    "cnn"
)

SCENARIOS = (
    "standard",
    "constant_tou",
    "variable_tou"
)

CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]

CLASSIFICATION_RULES = {
    "R16", "R17", "R18", "R19", "R20"
}


# ==================================================
# 2. IDENTIFY AVAILABLE REAL SCENARIOS
# ==================================================

@pytest.fixture(scope="module")
def available_samples():

    dataset = household_service.load_dataset(SPLIT)

    tariffs = tariff_service.load_tariff_data(SPLIT)

    daily_tariffs = tariffs.assign(

        forecast_day=tariffs["timestamp"].dt.normalize(),

        is_high=(
            tariffs["tariff_level"]
            .str.lower()
            .eq("high")
        )

    ).groupby(

        ["household_id", "forecast_day", "tariff_type"],

        observed=True

    ).agg(

        minimum_price=("price_gbp_per_kwh", "min"),

        maximum_price=("price_gbp_per_kwh", "max"),

        high_intervals=("is_high", "sum"),

        interval_count=("timestamp", "size")

    ).reset_index()

    windows = pd.DataFrame({

        "household_id": dataset["household_ids"],

        "forecast_day": pd.to_datetime(
            dataset["forecast_starts"]
        ).normalize(),

        "sample_index": np.arange(
            len(dataset["X"])
        )

    })

    samples = windows.merge(
        daily_tariffs,
        on=["household_id", "forecast_day"],
        how="inner"
    )

    samples = samples.loc[
        samples["interval_count"] == 48
    ].copy()

    samples["variable_price"] = ~np.isclose(

        samples["minimum_price"],

        samples["maximum_price"]

    )

    return {
        "dataset": dataset,
        "samples": samples
    }


# ==================================================
# 3. DYNAMIC REAL SCENARIO SELECTION
# ==================================================

@pytest.fixture(
    scope="module",
    params=SCENARIOS
)
def scenario(request, available_samples):

    scenario_name = request.param

    samples = available_samples["samples"]

    dataset = available_samples["dataset"]

    if scenario_name == "standard":

        candidates = samples.loc[
            (samples["tariff_type"] == "Std")
            & ~samples["variable_price"]
        ]

    elif scenario_name == "constant_tou":

        candidates = samples.loc[
            (samples["tariff_type"] == "ToU")
            & ~samples["variable_price"]
        ]

    else:

        candidates = samples.loc[
            (samples["tariff_type"] == "ToU")
            & samples["variable_price"]
            & (samples["high_intervals"] > 0)
        ]

    assert not candidates.empty, (
        f"No available samples for {scenario_name}"
    )

    for row in candidates.itertuples(index=False):

        index = int(row.sample_index)

        history = dataset["X"][index].copy()

        if history.sum() <= 0:

            continue

        household_id = str(row.household_id)

        forecast_date = row.forecast_day.strftime(
            "%Y-%m-%d"
        )

        tariffs = tariff_service.get_tariff_schedule(
            household_id,
            forecast_date,
            split=SPLIT
        )

        prices = np.asarray(
            tariffs["prices"],
            dtype=np.float64
        )

        levels = np.asarray([
            item["tariff_level"].lower()
            for item in tariffs["intervals"]
        ])

        if scenario_name == "variable_tou":

            high_mask = levels == "high"

            # Ensure the persistence forecast predicts
            # consumption during expensive intervals.

            if history[high_mask].sum() <= 0:

                continue

            high_indices = np.flatnonzero(high_mask)

            original_start = int(
                high_indices[
                    np.argmax(prices[high_indices])
                ]
            )

            if np.isclose(
                prices[original_start],
                prices.min()
            ):

                continue

        else:

            original_start = 10

        return {

            "name": scenario_name,

            "household_id": household_id,

            "forecast_date": forecast_date,

            "history": history,

            "tariffs": tariffs,

            "prices": prices,

            "levels": levels,

            "original_start": original_start

        }

    pytest.fail(
        f"No suitable forecasting window for "
        f"{scenario_name}"
    )


# ==================================================
# 4. COMMON RECOMMENDATION INTERFACE
# ==================================================

def recommend(scenario, **overrides):

    parameters = {

        "household_id": scenario["household_id"],

        "forecast_date": scenario["forecast_date"],

        "model": "baseline",

        "split": SPLIT,

        "include_classification": True

    }

    parameters.update(overrides)

    return recommendation_service.generate_recommendations(
        **parameters
    )


def recommendation_facts(result):

    return {
        item["fact"]
        for item in result["recommendations"]
    }


@pytest.fixture(
    scope="module",
    params=MODELS
)
def evaluation(request, scenario):

    model = request.param

    cost = cost_service.estimate_household_cost(

        scenario["household_id"],

        scenario["forecast_date"],

        model=model,

        split=SPLIT

    )

    classification = classification_service.classify_household(

        scenario["household_id"],

        scenario["forecast_date"],

        split=SPLIT

    )

    result = recommend(

        scenario,

        model=model,

        daily_budget_gbp=1.0

    )

    return {

        "model": model,

        "cost": cost,

        "classification": classification,

        "recommendations": result

    }


# ==================================================
# 5. FORECASTING AND COST EVIDENCE
# ==================================================

def test_recommendation_cost_evidence(
    scenario,
    evaluation
):

    result = evaluation["recommendations"]

    model = evaluation["model"]

    estimate = evaluation["cost"][
        "cost_estimates"
    ][model]

    consumption = np.asarray([

        item["consumption_kwh"]

        for item in estimate["intervals"]

    ], dtype=np.float64)

    expected_cost = (
        consumption * scenario["prices"]
    ).sum()

    assert result["status"] == "success"

    assert result["model"] == model

    assert result["household_id"] == (
        scenario["household_id"]
    )

    assert result["forecast_date"] == (
        scenario["forecast_date"]
    )

    assert result["dataset_split"] == SPLIT

    assert result["currency"] == "GBP"

    assert result["includes_standing_charge"] is False

    assert result[
        "predicted_daily_consumption_kwh"
    ] == pytest.approx(consumption.sum())

    assert result[
        "predicted_daily_cost_gbp"
    ] == pytest.approx(expected_cost)


# ==================================================
# 6. REAL CLASSIFICATION AND MODEL AGREEMENT
# ==================================================

def test_classification_agreement_integration(
    scenario,
    evaluation
):

    result = evaluation["recommendations"]

    classification = evaluation["classification"]

    evidence = result["evidence"]["classification"]

    model = evaluation["model"]

    estimate = evaluation["cost"][
        "cost_estimates"
    ][model]

    thresholds = classification["class_thresholds"]

    lower = thresholds["lower_threshold_kwh"]

    upper = thresholds["upper_threshold_kwh"]

    consumption = np.asarray([

        item["consumption_kwh"]

        for item in estimate["intervals"]

    ], dtype=np.float32)

    regression_labels = np.searchsorted(

        [lower, upper],

        consumption,

        side="right"

    )

    regression_categories = np.asarray(
        CLASS_NAMES
    )[regression_labels]

    classifier_categories = np.asarray(
        classification["categories"]
    )

    agreement = (
        regression_categories
        == classifier_categories
    )

    high_agreement = (

        (regression_categories == "HIGH")

        & (classifier_categories == "HIGH")

    )

    high_disagreement = (

        (regression_categories == "HIGH")

        != (classifier_categories == "HIGH")

    )

    assert result["classification_enabled"] is True

    assert evidence["forecasting_model"] == model

    assert evidence["total_agreement_intervals"] == (
        int(agreement.sum())
    )

    assert evidence["total_disagreement_intervals"] == (
        int((~agreement).sum())
    )

    assert evidence["high_agreement_intervals"] == (
        int(high_agreement.sum())
    )

    assert evidence["high_disagreement_intervals"] == (
        int(high_disagreement.sum())
    )

    assert evidence["model_agreement_percent"] == (
        pytest.approx(
            agreement.mean() * 100
        )
    )

    expected_distribution = Counter(
        classifier_categories
    )

    for category in CLASS_NAMES:

        assert evidence["class_distribution"][
            category
        ] == expected_distribution[category]

    comparison = evidence["interval_comparison"]

    assert len(comparison) == 48

    for index, interval in enumerate(comparison):

        assert interval["interval"] == index

        assert interval["classification_category"] == (
            classifier_categories[index]
        )

        assert interval["regression_category"] == (
            regression_categories[index]
        )

        assert interval["models_agree"] == (
            bool(agreement[index])
        )

        assert interval["time"] == (
            scenario["tariffs"]["intervals"][
                index
            ]["time"]
        )


# ==================================================
# 7. VERIFY FORWARD CHAINING INFERENCE TRACE
# ==================================================

def test_forward_chaining_trace_integration(
    evaluation
):

    result = evaluation["recommendations"]

    reasoning = result["reasoning"]

    catalogue = {

        rule.rule_id: rule

        for rule in ENERGY_RULES

    }

    known_facts = set(
        reasoning["initial_facts"]
    )

    initial_facts = known_facts.copy()

    fired_rules = set()

    trace = reasoning["inference_trace"]

    iterations = [
        item["iteration"]
        for item in trace
    ]

    assert iterations == sorted(iterations)

    # Rules in one iteration must use the facts
    # available at the beginning of that iteration.

    for iteration, entries in groupby(

        trace,

        key=lambda item: item["iteration"]

    ):

        previous_facts = known_facts.copy()

        new_facts = set()

        for entry in entries:

            rule_id = entry["rule_id"]

            assert rule_id in catalogue

            rule = catalogue[rule_id]

            assert set(
                rule.conditions
            ).issubset(previous_facts)

            assert set(
                entry["matched_conditions"]
            ) == set(rule.conditions)

            assert set(
                entry["inferred_facts"]
            ).issubset(rule.conclusions)

            assert entry["explanation"]

            new_facts.update(
                entry["inferred_facts"]
            )

            fired_rules.add(rule_id)

        known_facts.update(new_facts)

    assert known_facts == set(
        reasoning["final_facts"]
    )

    assert known_facts - initial_facts == set(
        reasoning["inferred_facts"]
    )

    assert fired_rules == set(
        reasoning["rules_fired"]
    )

    assert reasoning["number_of_rules_fired"] == (
        len(fired_rules)
    )


# ==================================================
# 8. TARIFF-DEPENDENT RECOMMENDATIONS
# ==================================================

def test_tariff_reasoning_integration(
    scenario,
    evaluation
):

    result = evaluation["recommendations"]

    initial_facts = set(
        result["reasoning"]["initial_facts"]
    )

    inferred_facts = set(
        result["reasoning"]["inferred_facts"]
    )

    if scenario["name"] == "standard":

        assert "standard_tariff" in initial_facts

    else:

        assert "time_of_use_tariff" in initial_facts

    if scenario["name"] in {
        "standard",
        "constant_tou"
    }:

        assert "constant_tariff" in initial_facts

        assert "no_tariff_shifting_benefit" in (
            inferred_facts
        )

        assert "load_shifting_opportunity" not in (
            inferred_facts
        )

    else:

        assert "variable_tariff" in initial_facts

        assert "cheaper_period_exists" in (
            initial_facts
        )

        assert "high_tariff_exists" in initial_facts

        assert "high_price_warning" in inferred_facts

        if result["evidence"][
            "high_tariff_consumption_kwh"
        ] > 0:

            assert "cost_reduction_opportunity" in (
                inferred_facts
            )

            assert "load_shifting_opportunity" in (
                inferred_facts
            )


# ==================================================
# 9. BUDGET MANAGEMENT
# ==================================================

def test_budget_reasoning_integration(
    scenario,
    evaluation
):

    result = evaluation["recommendations"]

    predicted_cost = result[
        "predicted_daily_cost_gbp"
    ]

    budget = result["daily_budget_gbp"]

    identifiers = recommendation_facts(result)

    assert budget == pytest.approx(1.0)

    if predicted_cost > budget:

        assert "budget_warning" in identifiers

        assert "budget_status_acceptable" not in (
            identifiers
        )

        if scenario["name"] in {
            "standard",
            "constant_tou"
        }:

            assert "recommend_consumption_reduction" in (
                identifiers
            )

    else:

        assert "budget_status_acceptable" in (
            identifiers
        )

        assert "budget_warning" not in identifiers


# ==================================================
# 10. RECOMMENDATION QUALITY AND JSON
# ==================================================

def test_recommendation_response_integrity(
    evaluation
):

    result = evaluation["recommendations"]

    recommendations = result["recommendations"]

    assert result["number_of_recommendations"] == (
        len(recommendations)
    )

    identifiers = [
        item["fact"]
        for item in recommendations
    ]

    assert len(identifiers) == len(set(identifiers))

    inferred_facts = set(
        result["reasoning"]["inferred_facts"]
    )

    assert set(identifiers).issubset(inferred_facts)

    priority = {
        "warning": 0,
        "success": 1,
        "info": 2
    }

    priorities = [

        priority[item["severity"]]

        for item in recommendations

    ]

    assert priorities == sorted(priorities)

    for item in recommendations:

        assert item["title"]

        assert item["message"]

        assert item["category"]

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


# ==================================================
# 11. REAL APPLIANCE OPTIMISATION INTEGRATION
# ==================================================

def test_appliance_optimisation_integration(
    scenario
):

    original_start = scenario["original_start"]

    appliance = {

        "appliance_name": "Flexible Test Appliance",

        "energy_kwh": 1.0,

        "duration_intervals": 1,

        "original_start": original_start,

        "earliest_start": 0,

        "latest_finish": 48

    }

    original_result = recommend(scenario)

    result = recommend(

        scenario,

        flexible_appliance_available=True,

        appliance=appliance

    )

    schedule = result["appliance_schedule"]

    assert schedule is not None

    assert schedule["evaluated_schedules"] == 48

    prices = scenario["prices"]

    expected_original_cost = float(
        prices[original_start]
    )

    expected_minimum_cost = float(
        prices.min()
    )

    expected_saving = (
        expected_original_cost
        - expected_minimum_cost
    )

    assert schedule["original_schedule"][
        "cost_gbp"
    ] == pytest.approx(expected_original_cost)

    assert schedule["optimised_schedule"][
        "cost_gbp"
    ] == pytest.approx(expected_minimum_cost)

    assert schedule[
        "potential_saving_gbp"
    ] == pytest.approx(expected_saving)

    if expected_saving > 1e-9:

        assert schedule[
            "feasible_alternative_schedule"
        ] is True

        assert "R07" in (
            result["reasoning"]["rules_fired"]
        )

        assert "recommend_appliance_rescheduling" in (
            recommendation_facts(result)
        )

    else:

        assert schedule[
            "feasible_alternative_schedule"
        ] is False

        assert "R07" not in (
            result["reasoning"]["rules_fired"]
        )

        assert schedule["original_schedule"] == (
            schedule["optimised_schedule"]
        )

    # Appliance savings must remain separate
    # from the original household forecast.

    assert result["predicted_daily_cost_gbp"] == (
        pytest.approx(
            original_result["predicted_daily_cost_gbp"]
        )
    )

    assert result[
        "predicted_daily_consumption_kwh"
    ] == pytest.approx(
        original_result["predicted_daily_consumption_kwh"]
    )

    json.dumps(result, allow_nan=False)


# ==================================================
# 12. RESTRICTED APPLIANCE SCHEDULE
# ==================================================

def test_restricted_appliance_integration(
    scenario
):

    original_start = scenario["original_start"]

    result = recommend(

        scenario,

        flexible_appliance_available=True,

        appliance={

            "appliance_name": "Restricted Appliance",

            "energy_kwh": 1.0,

            "duration_intervals": 1,

            "original_start": original_start,

            "earliest_start": original_start,

            "latest_finish": original_start + 1

        }

    )

    schedule = result["appliance_schedule"]

    assert schedule["evaluated_schedules"] == 1

    assert schedule["potential_saving_gbp"] == 0

    assert schedule[
        "feasible_alternative_schedule"
    ] is False

    assert schedule["original_schedule"] == (
        schedule["optimised_schedule"]
    )

    assert "R07" not in (
        result["reasoning"]["rules_fired"]
    )

    assert "recommend_appliance_rescheduling" not in (
        recommendation_facts(result)
    )


# ==================================================
# 13. OPTIONAL CLASSIFICATION COMPATIBILITY
# ==================================================

def test_classification_disabled_integration(
    scenario
):

    enabled = recommend(scenario)

    disabled = recommend(

        scenario,

        include_classification=False

    )

    assert disabled["classification_enabled"] is False

    assert disabled["classification"] is None

    assert "classification" not in disabled["evidence"]

    fired_rules = set(
        disabled["reasoning"]["rules_fired"]
    )

    assert fired_rules.isdisjoint(
        CLASSIFICATION_RULES
    )

    assert disabled["predicted_daily_cost_gbp"] == (
        pytest.approx(
            enabled["predicted_daily_cost_gbp"]
        )
    )

    assert disabled[
        "predicted_daily_consumption_kwh"
    ] == pytest.approx(
        enabled["predicted_daily_consumption_kwh"]
    )

    assert fired_rules == (

        set(enabled["reasoning"]["rules_fired"])

        - CLASSIFICATION_RULES

    )