import json

import numpy as np
import pandas as pd
import pytest

from services import household_service
from services import forecasting_service
from services import classification_service
from services import tariff_service
from services import cost_service


# ==================================================
# 1. CONFIGURATION
# ==================================================

SPLIT = "test"

MODELS = (
    "baseline",
    "random_forest",
    "cnn"
)

WINDOW_SIZE = 48


# ==================================================
# 2. SELECT REAL HOUSEHOLD SAMPLES
# ==================================================

@pytest.fixture(
    scope="module",
    params=["Std", "ToU"],
    ids=["Standard", "TimeOfUse"]
)
def sample(request):

    tariff_type = request.param

    dataset = household_service.load_dataset(
        SPLIT
    )

    tariffs = tariff_service.load_tariff_data(
        SPLIT
    )

    eligible_households = tariffs.loc[
        tariffs["tariff_type"] == tariff_type,
        "household_id"
    ].unique()

    matching_indices = np.flatnonzero(
        np.isin(
            dataset["household_ids"],
            eligible_households
        )
    )

    assert len(matching_indices) > 0, (
        f"No valid forecasting samples for "
        f"tariff type {tariff_type}"
    )

    index = int(matching_indices[0])

    household_id = str(
        dataset["household_ids"][index]
    )

    forecast_start = dataset[
        "forecast_starts"
    ][index]

    forecast_date = str(
        forecast_start.astype("datetime64[D]")
    )

    return {
        "household_id": household_id,
        "forecast_date": forecast_date,
        "forecast_start": str(forecast_start),
        "tariff_type": tariff_type,
        "history": dataset["X"][index].copy(),
        "actual": dataset["y"][index].copy()
    }


# ==================================================
# 3. EXECUTE REAL CONNECTED SERVICES
# ==================================================

@pytest.fixture(scope="module")
def responses(sample):

    household_id = sample["household_id"]

    forecast_date = sample["forecast_date"]

    history = household_service.get_household_history(
        household_id,
        forecast_date,
        split=SPLIT
    )

    actual = household_service.get_actual_consumption(
        household_id,
        forecast_date,
        split=SPLIT
    )

    tariffs = tariff_service.get_tariff_schedule(
        household_id,
        forecast_date,
        split=SPLIT
    )

    baseline = household_service.forecast_household(
        household_id,
        forecast_date,
        model="baseline",
        split=SPLIT
    )

    forecasts = household_service.forecast_household(
        household_id,
        forecast_date,
        model="both",
        split=SPLIT
    )

    baseline_cost = cost_service.estimate_household_cost(
        household_id,
        forecast_date,
        model="baseline",
        split=SPLIT
    )

    model_costs = cost_service.estimate_household_cost(
        household_id,
        forecast_date,
        model="both",
        split=SPLIT
    )

    classification = classification_service.classify_household(
        household_id,
        forecast_date,
        split=SPLIT
    )

    return {
        "history": history,
        "actual": actual,
        "tariffs": tariffs,
        "baseline": baseline,
        "forecasts": forecasts,
        "baseline_cost": baseline_cost,
        "model_costs": model_costs,
        "classification": classification
    }


def get_forecast(responses, model):

    if model == "baseline":

        return responses["baseline"][
            "forecasts"
        ][model]

    return responses["forecasts"][
        "forecasts"
    ][model]


def get_cost_estimate(responses, model):

    if model == "baseline":

        return responses["baseline_cost"][
            "cost_estimates"
        ][model]

    return responses["model_costs"][
        "cost_estimates"
    ][model]


# ==================================================
# 4. HOUSEHOLD HISTORY INTEGRATION
# ==================================================

def test_household_history_integration(
    sample,
    responses
):

    history = responses["history"]

    assert history["household_id"] == (
        sample["household_id"]
    )

    assert history["forecast_date"] == (
        sample["forecast_date"]
    )

    assert history["forecast_start"] == (
        sample["forecast_start"]
    )

    assert history["split"] == SPLIT

    assert history["number_of_readings"] == 48

    np.testing.assert_allclose(
        history["history"],
        sample["history"]
    )

    assert history[
        "previous_day_consumption_kwh"
    ] == pytest.approx(
        sample["history"].sum(dtype=np.float64)
    )


# ==================================================
# 5. RETROSPECTIVE ACTUAL CONSUMPTION
# ==================================================

def test_actual_consumption_integration(
    sample,
    responses
):

    actual = responses["actual"]

    assert actual["household_id"] == (
        sample["household_id"]
    )

    assert actual["forecast_date"] == (
        sample["forecast_date"]
    )

    assert len(
        actual["actual_consumption"]
    ) == 48

    np.testing.assert_allclose(
        actual["actual_consumption"],
        sample["actual"]
    )

    assert actual["actual_total_kwh"] == (
        pytest.approx(
            sample["actual"].sum(dtype=np.float64)
        )
    )


# ==================================================
# 6. ACTUAL TARIFF SCHEDULE INTEGRATION
# ==================================================

def test_tariff_schedule_integration(
    sample,
    responses
):

    result = responses["tariffs"]

    assert result["status"] == "success"

    assert result["tariff_type"] == (
        sample["tariff_type"]
    )

    assert result["number_of_intervals"] == 48

    source = tariff_service.load_tariff_data(
        SPLIT
    )

    start = pd.Timestamp(
        sample["forecast_date"]
    )

    end = start + pd.Timedelta(days=1)

    mask = (
        (
            source["household_id"]
            == sample["household_id"]
        )
        & (source["timestamp"] >= start)
        & (source["timestamp"] < end)
    )

    expected = source.loc[mask].sort_values(
        "timestamp"
    )

    assert len(expected) == 48

    np.testing.assert_allclose(
        result["prices"],
        expected["price_gbp_per_kwh"]
    )

    assert [
        item["tariff_level"]
        for item in result["intervals"]
    ] == expected["tariff_level"].tolist()


# ==================================================
# 7. FORECASTING SERVICE INTEGRATION
# ==================================================

@pytest.mark.parametrize("model", MODELS)
def test_forecasting_service_integration(
    sample,
    responses,
    model
):

    forecast = get_forecast(
        responses,
        model
    )

    direct_result = (
        forecasting_service.forecast_consumption(
            sample["history"],
            model=model
        )
    )

    direct = direct_result["forecasts"][model]

    predictions = np.asarray(
        forecast["predictions"],
        dtype=np.float64
    )

    assert predictions.shape == (48,)

    assert np.isfinite(predictions).all()

    assert np.all(predictions >= 0)

    np.testing.assert_allclose(
        predictions,
        direct["predictions"],
        rtol=1e-5,
        atol=1e-7
    )

    assert forecast["summary"][
        "total_consumption_kwh"
    ] == pytest.approx(
        predictions.sum()
    )

    assert len(forecast["intervals"]) == 48


# ==================================================
# 8. FORECASTING AND TARIFF COST INTEGRATION
# ==================================================

@pytest.mark.parametrize("model", MODELS)
def test_cost_service_integration(
    responses,
    model
):

    forecast = get_forecast(
        responses,
        model
    )

    estimate = get_cost_estimate(
        responses,
        model
    )

    tariffs = responses["tariffs"]

    consumption = np.asarray(
        forecast["predictions"],
        dtype=np.float64
    )

    prices = np.asarray(
        tariffs["prices"],
        dtype=np.float64
    )

    # Independently calculate expected costs.
    expected_costs = consumption * prices

    intervals = estimate["intervals"]

    assert len(intervals) == 48

    np.testing.assert_allclose(
        [
            item["consumption_kwh"]
            for item in intervals
        ],
        consumption,
        rtol=1e-5,
        atol=1e-7
    )

    np.testing.assert_allclose(
        [
            item["price_gbp_per_kwh"]
            for item in intervals
        ],
        prices
    )

    np.testing.assert_allclose(
        [
            item["cost_gbp"]
            for item in intervals
        ],
        expected_costs,
        rtol=1e-5,
        atol=1e-7
    )

    summary = estimate["summary"]

    assert summary[
        "total_cost_gbp"
    ] == pytest.approx(
        expected_costs.sum()
    )

    assert summary[
        "total_consumption_kwh"
    ] == pytest.approx(
        consumption.sum()
    )

    assert summary[
        "total_cost_pence"
    ] == pytest.approx(
        expected_costs.sum() * 100
    )

    # Verify the effective electricity price.
    if consumption.sum() > 0:

        assert summary[
            "effective_price_gbp_per_kwh"
        ] == pytest.approx(
            expected_costs.sum()
            / consumption.sum()
        )

    else:

        assert summary[
            "effective_price_gbp_per_kwh"
        ] is None

    # Independently verify tariff breakdowns.
    levels = np.asarray([
        item["tariff_level"]
        for item in tariffs["intervals"]
    ])

    breakdown = estimate["tariff_breakdown"]

    assert set(breakdown) == set(levels)

    for level in np.unique(levels):

        mask = levels == level

        assert breakdown[level][
            "number_of_intervals"
        ] == int(mask.sum())

        assert breakdown[level][
            "consumption_kwh"
        ] == pytest.approx(
            consumption[mask].sum()
        )

        assert breakdown[level][
            "cost_gbp"
        ] == pytest.approx(
            expected_costs[mask].sum()
        )

    # Verify interval alignment between all services.
    for index, interval in enumerate(intervals):

        assert interval["interval"] == index

        assert interval["time"] == (
            forecast["intervals"][index]["time"]
        )

        assert interval["time"] == (
            tariffs["intervals"][index]["time"]
        )

        assert interval["tariff_level"] == (
            tariffs["intervals"][index]["tariff_level"]
        )


# ==================================================
# 9. CLASSIFICATION SERVICE INTEGRATION
# ==================================================

def test_classification_service_integration(
    sample,
    responses
):

    result = responses["classification"]

    direct = classification_service.classify_consumption(
        sample["history"],
        sample["forecast_start"]
    )

    assert result["status"] == "success"

    assert result["model"] == "gradient_boosting"

    assert result["number_of_predictions"] == 48

    assert result["predictions"] == (
        direct["predictions"]
    )

    assert result["categories"] == (
        direct["categories"]
    )

    assert result["class_distribution"] == (
        direct["class_distribution"]
    )

    assert sum(
        result["class_distribution"].values()
    ) == 48

    assert result[
        "previous_day_consumption_kwh"
    ] == pytest.approx(
        sample["history"].sum(dtype=np.float64)
    )

    for index, interval in enumerate(
        result["intervals"]
    ):

        assert interval["interval"] == index

        assert interval["time"] == (
            responses["tariffs"]["intervals"][
                index
            ]["time"]
        )

        assert interval["category"] in {
            "LOW", "MEDIUM", "HIGH"
        }

    probabilities = [
        item["confidence"]
        for item in result["intervals"]
    ]

    assert result["summary"][
        "average_predicted_class_probability"
    ] == pytest.approx(
        np.mean(probabilities)
    )


# ==================================================
# 10. CROSS-SERVICE METADATA CONSISTENCY
# ==================================================

def test_cross_service_metadata(
    sample,
    responses
):

    for key in [
        "tariffs",
        "baseline",
        "forecasts",
        "baseline_cost",
        "model_costs",
        "classification"
    ]:

        result = responses[key]

        assert result["household_id"] == (
            sample["household_id"]
        )

        assert result["forecast_date"] == (
            sample["forecast_date"]
        )

        assert result["dataset_split"] == SPLIT

        assert result["time_zone"] == "GMT"

    assert responses["forecasts"][
        "selected_model"
    ] == "both"

    assert responses["model_costs"][
        "selected_model"
    ] == "both"

    assert set(
        responses["forecasts"]["forecasts"]
    ) == {"cnn", "random_forest"}

    assert set(
        responses["model_costs"]["cost_estimates"]
    ) == {"cnn", "random_forest"}

    for key in ["baseline_cost", "model_costs"]:

        assert responses[key][
            "includes_standing_charge"
        ] is False

        assert responses[key]["currency"] == "GBP"

        assert responses[key]["tariff_type"] == (
            sample["tariff_type"]
        )


# ==================================================
# 11. PERSISTENCE BASELINE DATA FLOW
# ==================================================

def test_baseline_uses_historical_consumption(
    sample,
    responses
):

    forecast = get_forecast(
        responses,
        "baseline"
    )

    np.testing.assert_allclose(
        forecast["predictions"],
        sample["history"]
    )

    assert forecast["summary"][
        "total_consumption_kwh"
    ] == pytest.approx(
        sample["history"].sum(dtype=np.float64)
    )

    # The expected result is derived exclusively
    # from previous-day consumption, not future
    # actual consumption.


# ==================================================
# 12. JSON COMPATIBILITY ACROSS ALL SERVICES
# ==================================================

def test_all_service_responses_json_compatible(
    responses
):

    for name, result in responses.items():

        serialised = json.dumps(
            result,
            allow_nan=False
        )

        assert json.loads(serialised) == result, (
            f"JSON round-trip failed for {name}"
        )