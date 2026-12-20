import numpy as np
import pytest

from django.contrib.auth import get_user_model
from rest_framework.test import APIClient

from services import household_service


BASE_URL = "/api/energy/households/"

HOUSEHOLD = "TEST001"

FORECAST_DATE = "2013-11-14"


# ==================================================
# 1. FIXTURES
# ==================================================

@pytest.fixture
def authenticated_client(db):

    user = get_user_model().objects.create_user(
        username="household_api_user",
        password="TestPassword123!"
    )

    client = APIClient()

    client.force_login(user)

    return client


@pytest.fixture
def mock_dataset(monkeypatch):

    dataset = {
        "X": np.array([
            [0.1] * 48,
            [0.2] * 48,
            [0.3] * 48
        ], dtype=np.float32),

        "y": np.array([
            [0.4] * 48,
            [0.5] * 48,
            [0.6] * 48
        ], dtype=np.float32),

        "household_ids": np.array([
            "TEST001",
            "TEST001",
            "TEST002"
        ]),

        "forecast_starts": np.array([
            "2013-11-14",
            "2013-11-15",
            "2013-11-14"
        ], dtype="datetime64[us]")
    }

    monkeypatch.setattr(
        household_service,
        "load_dataset",
        lambda split="test": dataset
    )

    return dataset


# ==================================================
# 2. AUTHENTICATION
# ==================================================

@pytest.mark.parametrize(
    "endpoint",
    [
        BASE_URL,
        BASE_URL + "TEST001/dates/",
        BASE_URL + "TEST001/history/",
        BASE_URL + "TEST001/actual/"
    ]
)
def test_authentication_required(endpoint):

    client = APIClient()

    response = client.get(endpoint)

    assert response.status_code == 403


# ==================================================
# 3. HOUSEHOLD LIST
# ==================================================

def test_household_list(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(BASE_URL)

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "success"

    assert result["data"]["total_households"] == 2

    assert len(result["data"]["households"]) == 2


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_household_dataset_split(
    authenticated_client,
    mock_dataset,
    split
):

    response = authenticated_client.get(
        BASE_URL,
        {"split": split}
    )

    assert response.status_code == 200

    assert response.json()["data"]["split"] == split


def test_invalid_dataset_split(
    authenticated_client
):

    response = authenticated_client.get(
        BASE_URL,
        {"split": "invalid"}
    )

    assert response.status_code == 400

    assert response.json()["status"] == "error"

    assert "split" in response.json()["errors"]


# ==================================================
# 4. AVAILABLE DATES
# ==================================================

def test_available_dates(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/dates/"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["total_available_days"] == 2

    assert result["available_dates"] == [
        "2013-11-14",
        "2013-11-15"
    ]


def test_unknown_household(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "UNKNOWN/dates/"
    )

    assert response.status_code == 404

    assert response.json()["status"] == "error"


def test_invalid_household_identifier(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "INVALID HOUSEHOLD/dates/"
    )

    assert response.status_code == 400


# ==================================================
# 5. HISTORICAL CONSUMPTION
# ==================================================

def test_household_history(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/history/",
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["household_id"] == HOUSEHOLD

    assert result["forecast_date"] == FORECAST_DATE

    assert result["number_of_readings"] == 48

    assert len(result["history"]) == 48

    assert result["history"] == pytest.approx(
        [0.1] * 48
    )

    assert result[
        "previous_day_consumption_kwh"
    ] == pytest.approx(4.8)


def test_history_uses_correct_date(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/history/",
        {"forecast_date": "2013-11-15"}
    )

    assert response.status_code == 200

    assert response.json()["data"][
        "history"
    ] == pytest.approx([0.2] * 48)


def test_history_excludes_future_consumption(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/history/",
        {"forecast_date": FORECAST_DATE}
    )

    result = response.json()["data"]

    assert "actual_consumption" not in result

    assert result["history"] == pytest.approx(
        [0.1] * 48
    )


def test_missing_forecast_date(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/history/"
    )

    assert response.status_code == 400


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
    mock_dataset,
    forecast_date
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/history/",
        {"forecast_date": forecast_date}
    )

    assert response.status_code == 400


def test_unavailable_forecast_date(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/history/",
        {"forecast_date": "2013-12-31"}
    )

    assert response.status_code == 404


# ==================================================
# 6. ACTUAL CONSUMPTION
# ==================================================

def test_actual_consumption(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/actual/",
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["household_id"] == HOUSEHOLD

    assert len(result["actual_consumption"]) == 48

    assert result[
        "actual_consumption"
    ] == pytest.approx([0.4] * 48)

    assert result[
        "actual_total_kwh"
    ] == pytest.approx(19.2)


def test_actual_consumption_unavailable(
    authenticated_client,
    mock_dataset
):

    response = authenticated_client.get(
        BASE_URL + "TEST001/actual/",
        {"forecast_date": "2013-12-31"}
    )

    assert response.status_code == 404


# ==================================================
# 7. SERVICE FAILURE HANDLING
# ==================================================

def test_dataset_unavailable(
    authenticated_client,
    monkeypatch
):

    def missing_dataset(split="test"):

        raise FileNotFoundError(
            "Missing forecasting dataset."
        )

    monkeypatch.setattr(
        household_service,
        "load_dataset",
        missing_dataset
    )

    response = authenticated_client.get(BASE_URL)

    assert response.status_code == 503

    assert response.json()["status"] == "error"


def test_unsupported_http_method(
    authenticated_client
):

    response = authenticated_client.post(
        BASE_URL,
        {},
        format="json"
    )

    assert response.status_code == 405


# ==================================================
# 8. REAL DATASET INTEGRATION
# ==================================================

def test_real_household_dataset(
    authenticated_client
):

    response = authenticated_client.get(
        BASE_URL,
        {"split": "test"}
    )

    assert response.status_code == 200

    households = response.json()["data"]["households"]

    assert len(households) > 0

    household_id = households[0]["household_id"]

    dates_response = authenticated_client.get(
        BASE_URL + f"{household_id}/dates/"
    )

    assert dates_response.status_code == 200

    forecast_date = dates_response.json()[
        "data"
    ]["available_dates"][0]

    history_response = authenticated_client.get(
        BASE_URL + f"{household_id}/history/",
        {"forecast_date": forecast_date}
    )

    actual_response = authenticated_client.get(
        BASE_URL + f"{household_id}/actual/",
        {"forecast_date": forecast_date}
    )

    assert history_response.status_code == 200

    assert actual_response.status_code == 200

    assert len(
        history_response.json()["data"]["history"]
    ) == 48

    assert len(
        actual_response.json()["data"][
            "actual_consumption"
        ]
    ) == 48