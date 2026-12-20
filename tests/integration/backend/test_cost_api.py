import math

from unittest.mock import Mock

import pytest

from rest_framework.test import APIClient

from services import cost_service
from services import household_service


BASE_URL = "/api/energy/households/"

COST_URL = BASE_URL + "TEST001/cost/"

FORECAST_DATE = "2013-11-14"


# ==================================================
# 1. AUTHENTICATION
# ==================================================

def test_cost_requires_authentication():

    response = APIClient().get(
        COST_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 403


# ==================================================
# 2. STANDARD TARIFF COST
# ==================================================

def test_standard_tariff_cost(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.get(
        COST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "model": "baseline"
        }
    )

    assert response.status_code == 200

    result = response.json()["data"]

    estimate = result["cost_estimates"]["baseline"]

    expected_cost = 48 * 0.2 * 0.2

    assert estimate["summary"][
        "total_cost_gbp"
    ] == pytest.approx(expected_cost)

    assert len(estimate["intervals"]) == 48


# ==================================================
# 3. VARIABLE TARIFF COST
# ==================================================

def test_variable_tariff_cost(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.get(
        BASE_URL + "TEST002/cost/",
        {
            "forecast_date": FORECAST_DATE,
            "model": "baseline"
        }
    )

    assert response.status_code == 200

    result = response.json()["data"]

    estimate = result["cost_estimates"]["baseline"]

    low_cost = 24 * 0.2 * 0.1

    high_cost = 24 * 0.2 * 0.4

    expected_cost = low_cost + high_cost

    assert estimate["summary"][
        "total_cost_gbp"
    ] == pytest.approx(expected_cost)


def test_interval_cost_calculation(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.get(
        BASE_URL + "TEST002/cost/",
        {
            "forecast_date": FORECAST_DATE,
            "model": "baseline"
        }
    )

    assert response.status_code == 200

    estimate = response.json()["data"][
        "cost_estimates"
    ]["baseline"]

    calculated_total = sum(

        row["consumption_kwh"]
        * row["price_gbp_per_kwh"]

        for row in estimate["intervals"]
    )

    assert estimate["summary"][
        "total_cost_gbp"
    ] == pytest.approx(calculated_total)


# ==================================================
# 4. DATA LEAKAGE PREVENTION
# ==================================================

def test_cost_uses_historical_forecast(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.get(
        COST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "model": "baseline"
        }
    )

    estimate = response.json()["data"][
        "cost_estimates"
    ]["baseline"]

    predicted_cost = 48 * 0.2 * 0.2

    actual_future_cost = 48 * 0.8 * 0.2

    total = estimate["summary"]["total_cost_gbp"]

    assert total == pytest.approx(predicted_cost)

    assert total != pytest.approx(
        actual_future_cost
    )


# ==================================================
# 5. MODEL SELECTION
# ==================================================

@pytest.mark.parametrize(
    "model",
    [
        "baseline",
        "cnn",
        "random_forest",
        "both"
    ]
)
def test_cost_model_selection(
    energy_client,
    monkeypatch,
    model
):

    mocked = Mock(return_value={})

    monkeypatch.setattr(
        cost_service,
        "estimate_household_cost",
        mocked
    )

    response = energy_client.get(
        COST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "model": model
        }
    )

    assert response.status_code == 200

    mocked.assert_called_once_with(
        household_id="TEST001",
        forecast_date=FORECAST_DATE,
        model=model,
        split="test"
    )


def test_default_cost_model(
    energy_client,
    monkeypatch
):

    mocked = Mock(return_value={})

    monkeypatch.setattr(
        cost_service,
        "estimate_household_cost",
        mocked
    )

    response = energy_client.get(
        COST_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 200

    assert mocked.call_args.kwargs[
        "model"
    ] == "cnn"


@pytest.mark.parametrize(
    "model",
    ["unknown", "gradient_boosting", ""]
)
def test_invalid_cost_model(
    energy_client,
    model
):

    response = energy_client.get(
        COST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "model": model
        }
    )

    assert response.status_code == 400


# ==================================================
# 6. DATASET AND DATE VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_cost_dataset_split(
    energy_client,
    monkeypatch,
    split
):

    mocked = Mock(return_value={})

    monkeypatch.setattr(
        cost_service,
        "estimate_household_cost",
        mocked
    )

    response = energy_client.get(
        COST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "split": split
        }
    )

    assert response.status_code == 200

    assert mocked.call_args.kwargs[
        "split"
    ] == split


def test_invalid_cost_split(
    energy_client
):

    response = energy_client.get(
        COST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "split": "invalid"
        }
    )

    assert response.status_code == 400


def test_missing_cost_date(
    energy_client
):

    response = energy_client.get(COST_URL)

    assert response.status_code == 400


def test_invalid_cost_date(
    energy_client
):

    response = energy_client.get(
        COST_URL,
        {"forecast_date": "2013-02-30"}
    )

    assert response.status_code == 400


def test_unknown_cost_household(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.get(
        BASE_URL + "UNKNOWN/cost/",
        {
            "forecast_date": FORECAST_DATE,
            "model": "baseline"
        }
    )

    assert response.status_code == 404


def test_unavailable_cost_date(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.get(
        COST_URL,
        {
            "forecast_date": "2013-12-31",
            "model": "baseline"
        }
    )

    assert response.status_code == 404


# ==================================================
# 7. SERVICE ERROR HANDLING
# ==================================================

def test_cost_service_unavailable(
    energy_client,
    monkeypatch
):

    mocked = Mock(
        side_effect=FileNotFoundError(
            "Required artifact unavailable."
        )
    )

    monkeypatch.setattr(
        cost_service,
        "estimate_household_cost",
        mocked
    )

    response = energy_client.get(
        COST_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 503


def test_unsupported_cost_method(
    energy_client
):

    response = energy_client.post(
        COST_URL,
        {},
        format="json"
    )

    assert response.status_code == 405


# ==================================================
# 8. REAL MODEL INTEGRATION
# ==================================================

@pytest.mark.parametrize(
    "model, expected_models",
    [
        ("baseline", {"baseline"}),
        ("cnn", {"cnn"}),
        ("random_forest", {"random_forest"}),
        ("both", {"cnn", "random_forest"})
    ]
)
def test_real_cost_estimates(
    energy_client,
    model,
    expected_models
):

    households = household_service.get_households(
        split="test"
    )

    household_id = households[
        "households"
    ][0]["household_id"]

    dates = household_service.get_available_dates(
        household_id,
        split="test"
    )

    forecast_date = dates["available_dates"][0]

    response = energy_client.get(
        BASE_URL + f"{household_id}/cost/",
        {
            "forecast_date": forecast_date,
            "model": model
        }
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["household_id"] == household_id

    assert result["forecast_date"] == forecast_date

    assert result["dataset_split"] == "test"

    assert set(
        result["cost_estimates"]
    ) == expected_models

    for estimate in result["cost_estimates"].values():

        assert len(estimate["intervals"]) == 48

        total = estimate["summary"][
            "total_cost_gbp"
        ]

        calculated_total = sum(
            row["consumption_kwh"]
            * row["price_gbp_per_kwh"]
            for row in estimate["intervals"]
        )

        assert math.isfinite(total)

        assert total >= 0

        assert total == pytest.approx(
            calculated_total
        )