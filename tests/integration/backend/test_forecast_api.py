import math
from unittest.mock import Mock

import numpy as np
import pytest

from django.contrib.auth import get_user_model
from rest_framework.test import APIClient

from services import household_service


BASE_URL = "/api/energy/households/"

FORECAST_URL = BASE_URL + "TEST001/forecast/"

FORECAST_DATE = "2013-11-14"


# ==================================================
# 1. FIXTURES
# ==================================================

@pytest.fixture
def authenticated_client(db):

    user = get_user_model().objects.create_user(
        username="forecast_api_user",
        password="TestPassword123!"
    )

    client = APIClient()

    client.force_login(user)

    return client


@pytest.fixture
def mock_dataset(monkeypatch):

    dataset = {
        "X": np.array(
            [[0.2] * 48],
            dtype=np.float32
        ),

        "y": np.array(
            [[0.8] * 48],
            dtype=np.float32
        ),

        "household_ids": np.array([
            "TEST001"
        ]),

        "forecast_starts": np.array(
            [FORECAST_DATE],
            dtype="datetime64[us]"
        )
    }

    monkeypatch.setattr(
        household_service,
        "load_dataset",
        lambda split="test": dataset
    )

    return dataset


@pytest.fixture
def mock_forecast(monkeypatch):

    mocked = Mock(
        return_value={
            "household_id": "TEST001",
            "forecast_date": FORECAST_DATE,
            "dataset_split": "test",
            "forecasts": {}
        }
    )

    monkeypatch.setattr(
        household_service,
        "forecast_household",
        mocked
    )

    return mocked


# ==================================================
# 2. AUTHENTICATION
# ==================================================

def test_forecast_requires_authentication():

    client = APIClient()

    response = client.get(
        FORECAST_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 403


# ==================================================
# 3. MODEL SELECTION
# ==================================================

@pytest.mark.parametrize(
    "model",
    [
        "baseline",
        "random_forest",
        "cnn",
        "both"
    ]
)
def test_forecast_model_selection(
    authenticated_client,
    mock_forecast,
    model
):

    response = authenticated_client.get(
        FORECAST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "model": model
        }
    )

    assert response.status_code == 200

    assert response.json()["status"] == "success"

    mock_forecast.assert_called_once_with(
        household_id="TEST001",
        forecast_date=FORECAST_DATE,
        model=model,
        split="test"
    )


def test_default_forecasting_model(
    authenticated_client,
    mock_forecast
):

    response = authenticated_client.get(
        FORECAST_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 200

    assert mock_forecast.call_args.kwargs[
        "model"
    ] == "cnn"


@pytest.mark.parametrize(
    "model",
    ["unknown", "gradient_boosting", ""]
)
def test_invalid_forecast_model(
    authenticated_client,
    mock_forecast,
    model
):

    response = authenticated_client.get(
        FORECAST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "model": model
        }
    )

    assert response.status_code == 400

    assert "model" in response.json()["errors"]

    mock_forecast.assert_not_called()


# ==================================================
# 4. DATASET SELECTION
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_forecast_dataset_selection(
    authenticated_client,
    mock_forecast,
    split
):

    response = authenticated_client.get(
        FORECAST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "split": split
        }
    )

    assert response.status_code == 200

    assert mock_forecast.call_args.kwargs[
        "split"
    ] == split


def test_invalid_forecast_split(
    authenticated_client,
    mock_forecast
):

    response = authenticated_client.get(
        FORECAST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "split": "production"
        }
    )

    assert response.status_code == 400

    mock_forecast.assert_not_called()


# ==================================================
# 5. DATE AND HOUSEHOLD VALIDATION
# ==================================================

def test_missing_forecast_date(
    authenticated_client,
    mock_forecast
):

    response = authenticated_client.get(
        FORECAST_URL
    )

    assert response.status_code == 400

    mock_forecast.assert_not_called()


@pytest.mark.parametrize(
    "forecast_date",
    [
        "invalid-date",
        "2013-02-30",
        "14-11-2013"
    ]
)
def test_invalid_forecast_date(
    authenticated_client,
    mock_forecast,
    forecast_date
):

    response = authenticated_client.get(
        FORECAST_URL,
        {"forecast_date": forecast_date}
    )

    assert response.status_code == 400

    mock_forecast.assert_not_called()


def test_unknown_forecast_household(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "UNKNOWN/forecast/",
        {
            "forecast_date": FORECAST_DATE,
            "model": "baseline"
        }
    )

    assert response.status_code == 404


def test_unavailable_forecast_date(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        FORECAST_URL,
        {
            "forecast_date": "2013-12-31",
            "model": "baseline"
        }
    )

    assert response.status_code == 404


# ==================================================
# 6. BASELINE INFERENCE
# ==================================================

def test_baseline_forecast(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        FORECAST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "model": "baseline"
        }
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["household_id"] == "TEST001"

    assert result["forecast_date"] == FORECAST_DATE

    assert result["dataset_split"] == "test"

    assert "baseline" in result["forecasts"]

    summary = result["forecasts"][
        "baseline"
    ]["summary"]

    assert summary[
        "total_consumption_kwh"
    ] == pytest.approx(9.6)


def test_forecast_uses_historical_data_only(
    authenticated_client,
    mock_dataset,
    monkeypatch
):

    original_function = (
        household_service.forecast_consumption
    )

    monitored_function = Mock(
        wraps=original_function
    )

    monkeypatch.setattr(
        household_service,
        "forecast_consumption",
        monitored_function
    )

    response = authenticated_client.get(
        FORECAST_URL,
        {
            "forecast_date": FORECAST_DATE,
            "model": "baseline"
        }
    )

    assert response.status_code == 200

    monitored_function.assert_called_once()

    provided_history = (
        monitored_function.call_args.args[0]
    )

    assert provided_history == pytest.approx(
        [0.2] * 48
    )

    assert provided_history != pytest.approx(
        [0.8] * 48
    )


# ==================================================
# 7. ERROR HANDLING
# ==================================================

def test_forecasting_model_unavailable(
    authenticated_client,
    monkeypatch
):

    mocked = Mock(
        side_effect=FileNotFoundError(
            "Model file unavailable."
        )
    )

    monkeypatch.setattr(
        household_service,
        "forecast_household",
        mocked
    )

    response = authenticated_client.get(
        FORECAST_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 503

    assert response.json()["status"] == "error"


def test_unsupported_forecast_http_method(
    authenticated_client
):

    response = authenticated_client.post(
        FORECAST_URL,
        {},
        format="json"
    )

    assert response.status_code == 405


# ==================================================
# 8. REAL TRAINED MODEL INTEGRATION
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
def test_real_forecasting_models(
    authenticated_client,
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

    response = authenticated_client.get(
        BASE_URL + f"{household_id}/forecast/",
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

    assert set(result["forecasts"]) == expected_models

    for forecast in result["forecasts"].values():

        total = forecast["summary"][
            "total_consumption_kwh"
        ]

        assert math.isfinite(total)

        assert total >= 0