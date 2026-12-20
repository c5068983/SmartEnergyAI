import math

from collections import Counter
from unittest.mock import Mock

import pytest

from rest_framework.test import APIClient

from services import classification_service
from services import household_service


BASE_URL = "/api/energy/households/"

CLASSIFICATION_URL = (
    BASE_URL + "TEST001/classification/"
)

FORECAST_DATE = "2013-11-14"

VALID_CLASSES = {
    "LOW",
    "MEDIUM",
    "HIGH"
}


# ==================================================
# 1. AUTHENTICATION
# ==================================================

def test_classification_requires_authentication():

    response = APIClient().get(
        CLASSIFICATION_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 403


# ==================================================
# 2. CLASSIFICATION SERVICE CONNECTION
# ==================================================

def test_classification_service_connection(
    energy_client,
    monkeypatch
):

    mocked = Mock(
        return_value={
            "household_id": "TEST001",
            "forecast_date": FORECAST_DATE,
            "dataset_split": "test",
            "intervals": []
        }
    )

    monkeypatch.setattr(
        classification_service,
        "classify_household",
        mocked
    )

    response = energy_client.get(
        CLASSIFICATION_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 200

    assert response.json()["status"] == "success"

    mocked.assert_called_once_with(
        household_id="TEST001",
        forecast_date=FORECAST_DATE,
        split="test"
    )


# ==================================================
# 3. DATASET SELECTION
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_classification_dataset_selection(
    energy_client,
    monkeypatch,
    split
):

    mocked = Mock(return_value={})

    monkeypatch.setattr(
        classification_service,
        "classify_household",
        mocked
    )

    response = energy_client.get(
        CLASSIFICATION_URL,
        {
            "forecast_date": FORECAST_DATE,
            "split": split
        }
    )

    assert response.status_code == 200

    assert mocked.call_args.kwargs[
        "split"
    ] == split


@pytest.mark.parametrize(
    "split",
    ["unknown", "production", ""]
)
def test_invalid_classification_split(
    energy_client,
    split
):

    response = energy_client.get(
        CLASSIFICATION_URL,
        {
            "forecast_date": FORECAST_DATE,
            "split": split
        }
    )

    assert response.status_code == 400

    assert "split" in response.json()["errors"]


# ==================================================
# 4. DATE VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "forecast_date",
    [
        "",
        "invalid-date",
        "2013-02-30",
        "14-11-2013"
    ]
)
def test_invalid_classification_date(
    energy_client,
    forecast_date
):

    response = energy_client.get(
        CLASSIFICATION_URL,
        {"forecast_date": forecast_date}
    )

    assert response.status_code == 400

    assert "forecast_date" in (
        response.json()["errors"]
    )


def test_missing_classification_date(
    energy_client
):

    response = energy_client.get(
        CLASSIFICATION_URL
    )

    assert response.status_code == 400


# ==================================================
# 5. HOUSEHOLD VALIDATION
# ==================================================

def test_invalid_classification_household(
    energy_client
):

    response = energy_client.get(
        BASE_URL + "INVALID HOUSEHOLD/classification/",
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 400


def test_unknown_classification_household(
    energy_client,
    energy_mock_history
):

    response = energy_client.get(
        BASE_URL + "UNKNOWN/classification/",
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 404


def test_unavailable_classification_date(
    energy_client,
    energy_mock_history
):

    response = energy_client.get(
        CLASSIFICATION_URL,
        {"forecast_date": "2013-12-31"}
    )

    assert response.status_code == 404


# ==================================================
# 6. ERROR HANDLING
# ==================================================

def test_classification_model_unavailable(
    energy_client,
    monkeypatch
):

    mocked = Mock(
        side_effect=FileNotFoundError(
            "Classification model unavailable."
        )
    )

    monkeypatch.setattr(
        classification_service,
        "classify_household",
        mocked
    )

    response = energy_client.get(
        CLASSIFICATION_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 503

    assert response.json()["status"] == "error"


def test_unsupported_classification_method(
    energy_client
):

    response = energy_client.post(
        CLASSIFICATION_URL,
        {},
        format="json"
    )

    assert response.status_code == 405


# ==================================================
# 7. REAL CLASSIFICATION MODEL FIXTURE
# ==================================================

@pytest.fixture
def real_classification(energy_client):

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

        BASE_URL
        + f"{household_id}/classification/",

        {"forecast_date": forecast_date}
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["household_id"] == household_id

    assert result["forecast_date"] == forecast_date

    assert result["dataset_split"] == "test"

    return result


# ==================================================
# 8. REAL CLASSIFICATION INFERENCE
# ==================================================

def test_real_classification_prediction_count(
    real_classification
):

    assert len(
        real_classification["intervals"]
    ) == 48


def test_classification_interval_order(
    real_classification
):

    intervals = real_classification["intervals"]

    assert [
        row["interval"] for row in intervals
    ] == list(range(48))


def test_classification_interval_timestamps(
    real_classification
):

    intervals = real_classification["intervals"]

    expected_times = [

        f"{index // 2:02d}:{(index % 2) * 30:02d}"

        for index in range(48)
    ]

    actual_times = [
        row["time"] for row in intervals
    ]

    assert actual_times == expected_times


def test_classification_valid_categories(
    real_classification
):

    for row in real_classification["intervals"]:

        assert row["category"] in VALID_CLASSES


def test_classification_probabilities(
    real_classification
):

    for row in real_classification["intervals"]:

        probabilities = row["probabilities"]

        assert set(probabilities) == VALID_CLASSES

        assert all(
            math.isfinite(value)
            and 0 <= value <= 1

            for value in probabilities.values()
        )

        assert sum(
            probabilities.values()
        ) == pytest.approx(1.0)


def test_classification_confidence(
    real_classification
):

    for row in real_classification["intervals"]:

        assert 0 <= row["confidence"] <= 1

        assert row["confidence"] == pytest.approx(
            row["probabilities"][row["category"]]
        )

        assert row["confidence"] == pytest.approx(
            max(row["probabilities"].values())
        )


def test_classification_distribution(
    real_classification
):

    distribution = real_classification[
        "class_distribution"
    ]

    observed = Counter(

        row["category"]

        for row in real_classification["intervals"]
    )

    assert sum(distribution.values()) == 48

    for category in VALID_CLASSES:

        assert distribution[category] == (
            observed.get(category, 0)
        )


def test_classification_thresholds(
    real_classification
):

    thresholds = real_classification[
        "class_thresholds"
    ]

    lower = thresholds[
        "lower_threshold_kwh"
    ]

    upper = thresholds[
        "upper_threshold_kwh"
    ]

    assert math.isfinite(lower)

    assert math.isfinite(upper)

    assert 0 <= lower < upper


def test_average_classification_confidence(
    real_classification
):

    expected = sum(

        row["confidence"]

        for row in real_classification["intervals"]

    ) / 48

    assert real_classification["summary"][
        "average_predicted_class_probability"
    ] == pytest.approx(expected)