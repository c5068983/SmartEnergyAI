import json
from copy import deepcopy

import numpy as np
import pytest

from reasoning import facts


# ==================================================
# 1. SYNTHETIC TEST FIXTURES
# ==================================================

@pytest.fixture
def make_cost_result(monkeypatch):

    # Isolate tests from the actual training dataset.
    monkeypatch.setattr(
        facts,
        "get_consumption_threshold",
        lambda: 0.35
    )

    def create(
        consumption=None,
        prices=None,
        levels=None,
        tariff_type="ToU"
    ):

        if consumption is None:
            consumption = [0.10] * 48

        if prices is None:
            prices = [0.1176] * 48

        if levels is None:
            levels = ["normal"] * 48

        intervals = []

        for index in range(48):

            intervals.append({
                "interval": index,
                "time": f"{index // 2:02d}:{index % 2 * 30:02d}",
                "consumption_kwh": consumption[index],
                "price_gbp_per_kwh": prices[index],
                "tariff_level": levels[index],
                "cost_gbp": consumption[index] * prices[index]
            })

        return {
            "household_id": "TEST001",
            "forecast_date": "2013-11-14",
            "dataset_split": "test",
            "tariff_type": tariff_type,
            "cost_estimates": {
                "cnn": {
                    "intervals": intervals,
                    "summary": {
                        "total_cost_gbp": float(
                            np.dot(consumption, prices)
                        )
                    }
                }
            }
        }

    return create


@pytest.fixture
def make_classification_result():

    def create(categories=None):

        if categories is None:
            categories = ["MEDIUM"] * 48

        return {
            "household_id": "TEST001",
            "forecast_date": "2013-11-14",
            "dataset_split": "test",
            "class_thresholds": {
                "lower_threshold_kwh": 0.062,
                "upper_threshold_kwh": 0.142
            },
            "class_distribution": {
                category: categories.count(category)
                for category in ["LOW", "MEDIUM", "HIGH"]
            },
            "summary": {
                "average_predicted_class_probability": 0.80
            },
            "intervals": [
                {
                    "interval": index,
                    "time": f"{index // 2:02d}:{index % 2 * 30:02d}",
                    "category": category,
                    "confidence": 0.80
                }
                for index, category in enumerate(categories)
            ]
        }

    return create


# ==================================================
# 2. TRAINING-DERIVED THRESHOLD
# ==================================================

def test_training_consumption_threshold(
    tmp_path,
    monkeypatch
):

    path = tmp_path / "train_windows.npz"

    targets = np.arange(
        48,
        dtype=np.float32
    ).reshape(1, 48)

    np.savez(path, y=targets)

    monkeypatch.setattr(facts, "TRAIN_DATA", path)

    facts.get_consumption_threshold.cache_clear()

    try:

        expected = np.quantile(targets, 0.90)

        assert facts.get_consumption_threshold() == (
            pytest.approx(expected)
        )

    finally:

        facts.get_consumption_threshold.cache_clear()


# ==================================================
# 3. TARIFF FACT GENERATION
# ==================================================

def test_standard_tariff(make_cost_result):

    cost = make_cost_result(
        tariff_type="Std",
        prices=[0.14228] * 48,
        levels=["flat"] * 48
    )

    result = facts.generate_facts(cost)

    assert "standard_tariff" in result["initial_facts"]

    assert "constant_tariff" in result["initial_facts"]

    assert "variable_tariff" not in result["initial_facts"]


def test_constant_time_of_use_tariff(make_cost_result):

    result = facts.generate_facts(make_cost_result())

    assert "time_of_use_tariff" in result["initial_facts"]

    assert "constant_tariff" in result["initial_facts"]

    assert "cheaper_period_exists" not in result["initial_facts"]


def test_variable_tariff(make_cost_result):

    cost = make_cost_result(
        prices=[0.1176] * 24 + [0.672] * 24,
        levels=["normal"] * 24 + ["high"] * 24
    )

    result = facts.generate_facts(cost)

    expected = {
        "variable_tariff",
        "cheaper_period_exists",
        "high_tariff_exists",
        "high_tariff_consumption_expected"
    }

    assert expected.issubset(result["initial_facts"])

    assert result["evidence"]["high_tariff_intervals"] == 24

    assert result["evidence"][
        "price_difference_gbp_per_kwh"
    ] == pytest.approx(0.5544)


def test_high_tariff_without_consumption(make_cost_result):

    cost = make_cost_result(
        consumption=[0.10] * 24 + [0.0] * 24,
        prices=[0.1176] * 24 + [0.672] * 24,
        levels=["normal"] * 24 + ["high"] * 24
    )

    result = facts.generate_facts(cost)

    assert "high_tariff_exists" in result["initial_facts"]

    assert "high_tariff_consumption_expected" not in (
        result["initial_facts"]
    )

    assert result["evidence"][
        "high_tariff_cost_gbp"
    ] == 0


def test_unknown_tariff_type(make_cost_result):

    cost = make_cost_result(tariff_type="unknown")

    with pytest.raises(ValueError):

        facts.generate_facts(cost)


# ==================================================
# 4. CONSUMPTION FACTS
# ==================================================

@pytest.mark.parametrize(
    "consumption,expected",
    [
        (0.349, False),
        (0.350, True),
        (0.351, True)
    ]
)
def test_high_consumption_boundary(
    make_cost_result,
    consumption,
    expected
):

    cost = make_cost_result(
        consumption=[consumption] + [0.10] * 47
    )

    result = facts.generate_facts(cost)

    assert (
        "high_consumption_expected" in result["initial_facts"]
    ) == expected

    assert result["evidence"][
        "high_consumption_intervals"
    ] == int(expected)


def test_high_consumption_during_high_tariff(
    make_cost_result
):

    cost = make_cost_result(
        consumption=[0.10] * 24 + [0.50] * 24,
        prices=[0.1176] * 24 + [0.672] * 24,
        levels=["normal"] * 24 + ["high"] * 24
    )

    result = facts.generate_facts(cost)

    assert "high_consumption_during_high_tariff" in (
        result["initial_facts"]
    )

    assert result["evidence"][
        "high_consumption_high_tariff_intervals"
    ] == 24

    assert result["evidence"][
        "high_tariff_consumption_kwh"
    ] == pytest.approx(12.0)

    assert result["evidence"][
        "high_tariff_cost_gbp"
    ] == pytest.approx(8.064)


# ==================================================
# 5. BUDGET FACTS
# ==================================================

@pytest.mark.parametrize(
    "budget,expected_fact",
    [
        (0.10, "daily_budget_exceeded"),
        (10.0, "daily_budget_within_limit"),
        (0.0, "daily_budget_exceeded")
    ]
)
def test_daily_budget(
    make_cost_result,
    budget,
    expected_fact
):

    result = facts.generate_facts(
        make_cost_result(),
        daily_budget_gbp=budget
    )

    assert "daily_budget_defined" in result["initial_facts"]

    assert expected_fact in result["initial_facts"]


def test_cost_equal_to_budget(make_cost_result):

    cost = make_cost_result()

    budget = cost["cost_estimates"]["cnn"]["summary"][
        "total_cost_gbp"
    ]

    result = facts.generate_facts(
        cost,
        daily_budget_gbp=budget
    )

    assert "daily_budget_within_limit" in result["initial_facts"]

    assert "daily_budget_exceeded" not in result["initial_facts"]


def test_no_budget_defined(make_cost_result):

    result = facts.generate_facts(make_cost_result())

    assert "daily_budget_defined" not in result["initial_facts"]

    assert result["evidence"]["daily_budget_gbp"] is None


@pytest.mark.parametrize(
    "budget",
    [-1, np.nan, np.inf, -np.inf]
)
def test_invalid_budget(make_cost_result, budget):

    with pytest.raises(ValueError):

        facts.generate_facts(
            make_cost_result(),
            daily_budget_gbp=budget
        )


# ==================================================
# 6. APPLIANCE AVAILABILITY
# ==================================================

@pytest.mark.parametrize("available", [True, False])
def test_flexible_appliance(
    make_cost_result,
    available
):

    result = facts.generate_facts(
        make_cost_result(),
        flexible_appliance_available=available
    )

    assert (
        "flexible_appliance_available"
        in result["initial_facts"]
    ) == available


@pytest.mark.parametrize("available", ["yes", 1, None])
def test_invalid_appliance_availability(
    make_cost_result,
    available
):

    with pytest.raises(ValueError):

        facts.generate_facts(
            make_cost_result(),
            flexible_appliance_available=available
        )


# ==================================================
# 7. FACT RESPONSE VALIDATION
# ==================================================

def test_missing_forecast_model(make_cost_result):

    with pytest.raises(ValueError):

        facts.generate_facts(
            make_cost_result(),
            model="unknown"
        )


def test_incorrect_interval_count(make_cost_result):

    cost = make_cost_result()

    cost["cost_estimates"]["cnn"]["intervals"].pop()

    with pytest.raises(ValueError):

        facts.generate_facts(cost)


def test_numerical_evidence(make_cost_result):

    result = facts.generate_facts(make_cost_result())

    evidence = result["evidence"]

    assert evidence[
        "predicted_daily_consumption_kwh"
    ] == pytest.approx(4.8)

    assert evidence[
        "predicted_daily_cost_gbp"
    ] == pytest.approx(0.56448)

    assert evidence[
        "consumption_threshold_kwh"
    ] == pytest.approx(0.35)

    assert result["number_of_facts"] == len(
        result["initial_facts"]
    )


def test_original_fact_response_json_compatible(
    make_cost_result
):

    result = facts.generate_facts(make_cost_result())

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


# ==================================================
# 8. CLASSIFICATION FACT GENERATION
# ==================================================

def test_classification_high_during_high_tariff(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result(
        consumption=[0.20] * 24 + [0.10] * 24,
        prices=[0.672] * 24 + [0.1176] * 24,
        levels=["high"] * 24 + ["normal"] * 24
    )

    classification = make_classification_result(
        ["HIGH"] * 24 + ["MEDIUM"] * 24
    )

    original = facts.generate_facts(cost)

    result = facts.add_classification_facts(
        original,
        cost,
        classification
    )

    assert "relative_high_consumption_predicted" in (
        result["initial_facts"]
    )

    assert "relative_high_during_high_tariff" in (
        result["initial_facts"]
    )

    assert "high_category_agreement_exists" in (
        result["initial_facts"]
    )

    # Relative HIGH must remain separate from
    # the 90th-percentile consumption warning.
    assert "high_consumption_expected" not in (
        result["initial_facts"]
    )

    evidence = result["evidence"]["classification"]

    assert evidence["classification_high_intervals"] == 24

    assert evidence["classification_high_tariff_intervals"] == 24

    assert evidence["high_agreement_intervals"] == 24

    assert evidence["model_agreement_percent"] == 100


def test_low_classification_during_high_tariff(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result(
        consumption=[0.04] * 48,
        prices=[0.672] * 48,
        levels=["high"] * 48
    )

    classification = make_classification_result(
        ["LOW"] * 48
    )

    result = facts.add_classification_facts(
        facts.generate_facts(cost),
        cost,
        classification
    )

    assert "relative_low_during_high_tariff" in (
        result["initial_facts"]
    )

    assert "relative_high_consumption_predicted" not in (
        result["initial_facts"]
    )

    assert result["evidence"]["classification"][
        "classification_low_high_tariff_intervals"
    ] == 48


# ==================================================
# 9. MODEL AGREEMENT AND DISAGREEMENT
# ==================================================

def test_model_agreement_and_disagreement(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result(
        consumption=[0.20] * 48
    )

    classification = make_classification_result(
        ["HIGH"] * 24 + ["MEDIUM"] * 24
    )

    result = facts.add_classification_facts(
        facts.generate_facts(cost),
        cost,
        classification
    )

    evidence = result["evidence"]["classification"]

    assert evidence["high_agreement_intervals"] == 24

    assert evidence["high_disagreement_intervals"] == 24

    assert evidence["total_agreement_intervals"] == 24

    assert evidence["total_disagreement_intervals"] == 24

    assert evidence["model_agreement_percent"] == 50

    assert "high_category_agreement_exists" in (
        result["initial_facts"]
    )

    assert "high_category_disagreement_exists" in (
        result["initial_facts"]
    )


def test_low_medium_disagreement_is_not_high_disagreement(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result(
        consumption=[0.04] * 48
    )

    classification = make_classification_result(
        ["MEDIUM"] * 48
    )

    result = facts.add_classification_facts(
        facts.generate_facts(cost),
        cost,
        classification
    )

    evidence = result["evidence"]["classification"]

    assert evidence["total_disagreement_intervals"] == 48

    assert evidence["high_disagreement_intervals"] == 0

    assert evidence["model_agreement_percent"] == 0

    assert "high_category_disagreement_exists" not in (
        result["initial_facts"]
    )


# ==================================================
# 10. CLASSIFICATION ALIGNMENT VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "key,value",
    [
        ("household_id", "WRONG001"),
        ("forecast_date", "2013-11-15"),
        ("dataset_split", "validation")
    ]
)
def test_classification_metadata_mismatch(
    make_cost_result,
    make_classification_result,
    key,
    value
):

    cost = make_cost_result()

    classification = make_classification_result()

    classification[key] = value

    with pytest.raises(ValueError):

        facts.add_classification_facts(
            facts.generate_facts(cost),
            cost,
            classification
        )


def test_classification_interval_count(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result()

    classification = make_classification_result()

    classification["intervals"].pop()

    with pytest.raises(ValueError):

        facts.add_classification_facts(
            facts.generate_facts(cost),
            cost,
            classification
        )


def test_classification_interval_order(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result()

    classification = make_classification_result()

    classification["intervals"][0]["interval"] = 1

    with pytest.raises(ValueError):

        facts.add_classification_facts(
            facts.generate_facts(cost),
            cost,
            classification
        )


def test_classification_timestamp_mismatch(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result()

    classification = make_classification_result()

    classification["intervals"][0]["time"] = "12:00"

    with pytest.raises(ValueError):

        facts.add_classification_facts(
            facts.generate_facts(cost),
            cost,
            classification
        )


# ==================================================
# 11. INVALID CLASSIFICATION INPUTS
# ==================================================

@pytest.mark.parametrize(
    "lower,upper",
    [
        (0.20, 0.10),
        (0.10, 0.10),
        (-0.10, 0.20),
        (np.nan, 0.20),
        (0.10, np.inf)
    ]
)
def test_invalid_classification_thresholds(
    make_cost_result,
    make_classification_result,
    lower,
    upper
):

    cost = make_cost_result()

    classification = make_classification_result()

    classification["class_thresholds"] = {
        "lower_threshold_kwh": lower,
        "upper_threshold_kwh": upper
    }

    with pytest.raises(ValueError):

        facts.add_classification_facts(
            facts.generate_facts(cost),
            cost,
            classification
        )


def test_invalid_classification_category(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result()

    classification = make_classification_result()

    classification["intervals"][0]["category"] = "UNKNOWN"

    with pytest.raises(ValueError):

        facts.add_classification_facts(
            facts.generate_facts(cost),
            cost,
            classification
        )


@pytest.mark.parametrize(
    "invalid_value",
    [-0.1, np.nan, np.inf]
)
def test_invalid_regression_prediction(
    make_cost_result,
    make_classification_result,
    invalid_value
):

    cost = make_cost_result()

    original = facts.generate_facts(cost)

    cost["cost_estimates"]["cnn"]["intervals"][0][
        "consumption_kwh"
    ] = invalid_value

    with pytest.raises(ValueError):

        facts.add_classification_facts(
            original,
            cost,
            make_classification_result()
        )


# ==================================================
# 12. PRESERVE ORIGINAL FACTS AND EVIDENCE
# ==================================================

def test_classification_preserves_original_facts(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result()

    original = facts.generate_facts(cost)

    original_copy = deepcopy(original)

    result = facts.add_classification_facts(
        original,
        cost,
        make_classification_result()
    )

    assert original == original_copy

    assert set(original["initial_facts"]).issubset(
        result["initial_facts"]
    )

    assert "classification" not in original["evidence"]

    assert "classification" in result["evidence"]


def test_classification_evidence_json_compatible(
    make_cost_result,
    make_classification_result
):

    cost = make_cost_result()

    result = facts.add_classification_facts(
        facts.generate_facts(cost),
        cost,
        make_classification_result()
    )

    evidence = result["evidence"]["classification"]

    assert len(evidence["interval_comparison"]) == 48

    assert (
        evidence["total_agreement_intervals"]
        + evidence["total_disagreement_intervals"]
    ) == 48

    assert result["number_of_facts"] == len(
        result["initial_facts"]
    )

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


# ==================================================
# 13. HOUSEHOLD FACT INTERFACE
# ==================================================

def test_generate_household_facts(
    make_cost_result,
    monkeypatch
):

    cost = make_cost_result()

    def mock_cost(
        household_id,
        forecast_date,
        model,
        split
    ):

        assert household_id == "TEST001"
        assert forecast_date == "2013-11-14"
        assert model == "cnn"
        assert split == "test"

        return cost

    monkeypatch.setattr(
        facts,
        "estimate_household_cost",
        mock_cost
    )

    result = facts.generate_household_facts(
        "TEST001",
        "2013-11-14",
        model="cnn",
        daily_budget_gbp=10.0
    )

    assert result["household_id"] == "TEST001"

    assert "daily_budget_within_limit" in (
        result["initial_facts"]
    )