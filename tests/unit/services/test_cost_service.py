import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from services import cost_service as service
from services import household_service
from services import tariff_service
from services import forecasting_service


# ==================================================
# 1. SYNTHETIC HOUSEHOLD AND TARIFF DATA
# ==================================================

@pytest.fixture
def synthetic_data(monkeypatch):

    history = np.array(
        [0.10] * 12
        + [0.20] * 24
        + [0.30] * 12,
        dtype=np.float32
    )

    actual = np.full(
        48, 0.50, dtype=np.float32
    )

    dataset = {
        "X": history.reshape(1, 48),
        "y": actual.reshape(1, 48),
        "household_ids": np.array(["TEST001"]),
        "forecast_starts": np.array(
            ["2013-11-14"],
            dtype="datetime64[us]"
        )
    }

    tariffs = pd.DataFrame({
        "household_id": ["TEST001"] * 48,
        "timestamp": pd.date_range(
            "2013-11-14",
            periods=48,
            freq="30min"
        ),
        "tariff_type": ["ToU"] * 48,
        "tariff_level": (
            ["low"] * 12
            + ["normal"] * 24
            + ["high"] * 12
        ),
        "price_gbp_per_kwh": (
            [0.0399] * 12
            + [0.1176] * 24
            + [0.672] * 12
        )
    })

    monkeypatch.setattr(
        household_service,
        "load_dataset",
        lambda split="test": dataset
    )

    monkeypatch.setattr(
        tariff_service,
        "load_tariff_data",
        lambda split="test": tariffs
    )

    return {
        "dataset": dataset,
        "tariffs": tariffs
    }


def estimate(model="baseline", split="test"):

    return service.estimate_household_cost(
        "TEST001",
        "2013-11-14",
        model=model,
        split=split
    )


# ==================================================
# 2. INTERVAL COST CALCULATIONS
# ==================================================

@pytest.mark.parametrize(
    "consumption,price,expected",
    [
        (0.20, 0.1176, 0.02352),
        (1.00, 0.672, 0.672),
        (0.00, 0.672, 0.0)
    ]
)
def test_interval_cost_calculation(
    consumption,
    price,
    expected
):

    values = np.full(48, consumption)

    prices = np.full(48, price)

    result = service.calculate_interval_costs(
        values,
        prices
    )

    np.testing.assert_allclose(
        result,
        [expected] * 48
    )


# ==================================================
# 3. COST RESPONSE METADATA
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_cost_response_metadata(
    synthetic_data,
    split
):

    result = estimate(split=split)

    assert result["status"] == "success"

    assert result["household_id"] == "TEST001"

    assert result["forecast_date"] == "2013-11-14"

    assert result["dataset_split"] == split

    assert result["selected_model"] == "baseline"

    assert result["tariff_type"] == "ToU"

    assert result["currency"] == "GBP"

    assert result["time_zone"] == "GMT"

    assert result["includes_standing_charge"] is False


# ==================================================
# 4. HALF-HOUR COST ALIGNMENT
# ==================================================

def test_interval_cost_alignment(synthetic_data):

    result = estimate()

    intervals = result["cost_estimates"]["baseline"][
        "intervals"
    ]

    history = synthetic_data["dataset"]["X"][0]

    prices = synthetic_data["tariffs"][
        "price_gbp_per_kwh"
    ].to_numpy()

    assert len(intervals) == 48

    for index, interval in enumerate(intervals):

        expected_time = (
            f"{index // 2:02d}:"
            f"{index % 2 * 30:02d}"
        )

        expected_cost = float(
            history[index] * prices[index]
        )

        assert interval["interval"] == index

        assert interval["time"] == expected_time

        assert interval["consumption_kwh"] == (
            pytest.approx(history[index])
        )

        assert interval["price_gbp_per_kwh"] == (
            pytest.approx(prices[index])
        )

        assert interval["cost_gbp"] == (
            pytest.approx(expected_cost)
        )

        assert interval["cost_pence"] == (
            pytest.approx(expected_cost * 100)
        )


# ==================================================
# 5. DAILY COST SUMMARY
# ==================================================

def test_daily_cost_summary(synthetic_data):

    result = estimate()

    summary = result["cost_estimates"]["baseline"][
        "summary"
    ]

    expected_total = 3.03156

    assert summary[
        "total_consumption_kwh"
    ] == pytest.approx(9.6)

    assert summary[
        "total_cost_gbp"
    ] == pytest.approx(expected_total)

    assert summary[
        "total_cost_pence"
    ] == pytest.approx(expected_total * 100)

    assert summary[
        "average_interval_cost_gbp"
    ] == pytest.approx(expected_total / 48)

    assert summary[
        "minimum_interval_cost_gbp"
    ] == pytest.approx(0.00399)

    assert summary[
        "maximum_interval_cost_gbp"
    ] == pytest.approx(0.2016)

    assert summary[
        "effective_price_gbp_per_kwh"
    ] == pytest.approx(expected_total / 9.6)


# ==================================================
# 6. TARIFF COST BREAKDOWN
# ==================================================

def test_tariff_cost_breakdown(synthetic_data):

    result = estimate()

    breakdown = result["cost_estimates"]["baseline"][
        "tariff_breakdown"
    ]

    expected = {
        "low": (12, 1.2, 0.04788),
        "normal": (24, 4.8, 0.56448),
        "high": (12, 3.6, 2.4192)
    }

    assert set(breakdown) == set(expected)

    for level, values in expected.items():

        count, consumption, cost = values

        assert breakdown[level][
            "number_of_intervals"
        ] == count

        assert breakdown[level][
            "consumption_kwh"
        ] == pytest.approx(consumption)

        assert breakdown[level][
            "cost_gbp"
        ] == pytest.approx(cost)

    assert sum(
        item["cost_gbp"]
        for item in breakdown.values()
    ) == pytest.approx(3.03156)


# ==================================================
# 7. CONSTANT TARIFF CALCULATIONS
# ==================================================

@pytest.mark.parametrize(
    "tariff_type,level,price",
    [
        ("Std", "flat", 0.14228),
        ("ToU", "normal", 0.1176),
        ("ToU", "high", 0.672)
    ]
)
def test_constant_tariff_cost(
    synthetic_data,
    tariff_type,
    level,
    price
):

    tariffs = synthetic_data["tariffs"]

    tariffs["tariff_type"] = tariff_type

    tariffs["tariff_level"] = level

    tariffs["price_gbp_per_kwh"] = price

    result = estimate()

    summary = result["cost_estimates"]["baseline"][
        "summary"
    ]

    assert summary[
        "total_cost_gbp"
    ] == pytest.approx(9.6 * price)

    assert summary[
        "effective_price_gbp_per_kwh"
    ] == pytest.approx(price)


# ==================================================
# 8. ZERO CONSUMPTION AND ZERO PRICE
# ==================================================

def test_zero_consumption_cost(synthetic_data):

    synthetic_data["dataset"]["X"][:] = 0

    result = estimate()

    summary = result["cost_estimates"]["baseline"][
        "summary"
    ]

    assert summary["total_consumption_kwh"] == 0

    assert summary["total_cost_gbp"] == 0

    # Effective price is undefined when no
    # electricity has been consumed.
    assert summary[
        "effective_price_gbp_per_kwh"
    ] is None


def test_zero_price_cost(synthetic_data):

    synthetic_data["tariffs"][
        "price_gbp_per_kwh"
    ] = 0.0

    result = estimate()

    summary = result["cost_estimates"]["baseline"][
        "summary"
    ]

    assert summary[
        "total_consumption_kwh"
    ] == pytest.approx(9.6)

    assert summary["total_cost_gbp"] == 0

    assert summary[
        "effective_price_gbp_per_kwh"
    ] == 0


# ==================================================
# 9. FORECAST AND ACTUAL DATA SEPARATION
# ==================================================

def test_cost_does_not_use_future_consumption(
    synthetic_data
):

    first = estimate()

    # Change future actual consumption without
    # changing the historical model inputs.
    synthetic_data["dataset"]["y"][:] = 5.0

    second = estimate()

    assert first == second


# ==================================================
# 10. MULTI-MODEL COST ESTIMATION
# ==================================================

def test_both_forecasting_models(
    synthetic_data,
    monkeypatch
):

    mock_model = Mock(
        return_value=np.full(
            48, 0.20, dtype=np.float32
        )
    )

    monkeypatch.setattr(
        forecasting_service,
        "run_model",
        mock_model
    )

    result = estimate(model="both")

    assert set(result["cost_estimates"]) == {
        "cnn",
        "random_forest"
    }

    assert mock_model.call_count == 2

    for cost in result["cost_estimates"].values():

        assert len(cost["intervals"]) == 48

        assert cost["summary"][
            "total_consumption_kwh"
        ] == pytest.approx(9.6)

        assert cost["summary"][
            "total_cost_gbp"
        ] == pytest.approx(2.27304)


@pytest.mark.parametrize(
    "model",
    ["cnn", "random_forest"]
)
def test_single_forecasting_model(
    synthetic_data,
    monkeypatch,
    model
):

    monkeypatch.setattr(
        forecasting_service,
        "run_model",
        Mock(
            return_value=np.full(
                48, 0.20, dtype=np.float32
            )
        )
    )

    result = estimate(model=model)

    assert result["selected_model"] == model

    assert set(result["cost_estimates"]) == {
        model
    }


# ==================================================
# 11. INVALID CONSUMPTION AND PRICES
# ==================================================

@pytest.mark.parametrize(
    "invalid_value",
    [-0.10, np.nan, np.inf]
)
def test_invalid_consumption(
    synthetic_data,
    invalid_value
):

    synthetic_data["dataset"]["X"][0, 0] = (
        invalid_value
    )

    with pytest.raises(ValueError):

        estimate()


@pytest.mark.parametrize(
    "invalid_price",
    [-0.10, np.nan, np.inf]
)
def test_invalid_price(
    synthetic_data,
    invalid_price
):

    synthetic_data["tariffs"].loc[
        0, "price_gbp_per_kwh"
    ] = invalid_price

    with pytest.raises(ValueError):

        estimate()


def test_unsupported_model(synthetic_data):

    with pytest.raises(ValueError):

        estimate(model="unknown")


# ==================================================
# 12. JSON RESPONSE COMPATIBILITY
# ==================================================

def test_cost_response_json(synthetic_data):

    result = estimate()

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


# ==================================================
# 13. ORIGINAL DATA PRESERVATION
# ==================================================

def test_original_data_not_modified(
    synthetic_data
):

    original_history = (
        synthetic_data["dataset"]["X"].copy()
    )

    original_actual = (
        synthetic_data["dataset"]["y"].copy()
    )

    original_tariffs = (
        synthetic_data["tariffs"].copy(deep=True)
    )

    estimate()

    np.testing.assert_array_equal(
        synthetic_data["dataset"]["X"],
        original_history
    )

    np.testing.assert_array_equal(
        synthetic_data["dataset"]["y"],
        original_actual
    )

    pd.testing.assert_frame_equal(
        synthetic_data["tariffs"],
        original_tariffs
    )