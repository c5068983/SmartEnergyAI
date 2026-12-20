import pytest

from rest_framework.test import APIClient

from services import household_service
from services import tariff_service


BASE_URL = "/api/energy/households/"

TARIFF_URL = BASE_URL + "TEST001/tariff/"

FORECAST_DATE = "2013-11-14"


# ==================================================
# 1. AUTHENTICATION
# ==================================================

def test_tariff_requires_authentication():

    response = APIClient().get(
        TARIFF_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 403


# ==================================================
# 2. STANDARD TARIFF
# ==================================================

def test_standard_tariff(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.get(
        TARIFF_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["household_id"] == "TEST001"

    assert result["forecast_date"] == FORECAST_DATE

    assert result["tariff_type"] == "Std"

    assert result["number_of_intervals"] == 48

    assert result["prices"] == pytest.approx(
        [0.2] * 48
    )

    assert result["summary"][
        "has_price_variation"
    ] is False


# ==================================================
# 3. VARIABLE TARIFF
# ==================================================

def test_variable_tariff(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.get(
        BASE_URL + "TEST002/tariff/",
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 200

    result = response.json()["data"]

    summary = result["summary"]

    assert result["tariff_type"] == "ToU"

    assert summary["has_price_variation"] is True

    assert summary[
        "minimum_price_gbp_per_kwh"
    ] == pytest.approx(0.1)

    assert summary[
        "maximum_price_gbp_per_kwh"
    ] == pytest.approx(0.4)

    assert summary[
        "price_difference_gbp_per_kwh"
    ] == pytest.approx(0.3)

    assert len(summary["cheapest_intervals"]) == 24

    assert len(
        summary["most_expensive_intervals"]
    ) == 24


def test_tariff_interval_alignment(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.get(
        TARIFF_URL,
        {"forecast_date": FORECAST_DATE}
    )

    intervals = response.json()["data"]["intervals"]

    assert len(intervals) == 48

    assert intervals[0]["time"] == "00:00"

    assert intervals[-1]["time"] == "23:30"

    assert [
        row["interval"] for row in intervals
    ] == list(range(48))


def test_tariff_currency_conversion(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.get(
        TARIFF_URL,
        {"forecast_date": FORECAST_DATE}
    )

    result = response.json()["data"]

    assert result["currency"] == "GBP"

    for row in result["intervals"]:

        assert row[
            "price_pence_per_kwh"
        ] == pytest.approx(
            row["price_gbp_per_kwh"] * 100
        )


# ==================================================
# 4. VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_tariff_dataset_split(
    energy_client,
    energy_mock_tariffs,
    split
):

    response = energy_client.get(
        TARIFF_URL,
        {
            "forecast_date": FORECAST_DATE,
            "split": split
        }
    )

    assert response.status_code == 200

    assert response.json()["data"][
        "dataset_split"
    ] == split


def test_invalid_tariff_split(
    energy_client
):

    response = energy_client.get(
        TARIFF_URL,
        {
            "forecast_date": FORECAST_DATE,
            "split": "invalid"
        }
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "forecast_date",
    [
        "",
        "invalid-date",
        "2013-02-30"
    ]
)
def test_invalid_tariff_date(
    energy_client,
    forecast_date
):

    response = energy_client.get(
        TARIFF_URL,
        {"forecast_date": forecast_date}
    )

    assert response.status_code == 400


def test_missing_tariff_date(
    energy_client
):

    response = energy_client.get(
        TARIFF_URL
    )

    assert response.status_code == 400


def test_unknown_tariff_household(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.get(
        BASE_URL + "UNKNOWN/tariff/",
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 404


def test_unavailable_tariff_date(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.get(
        TARIFF_URL,
        {"forecast_date": "2013-12-31"}
    )

    assert response.status_code == 404


# ==================================================
# 5. SERVICE ERRORS
# ==================================================

def test_tariff_dataset_unavailable(
    energy_client,
    monkeypatch
):

    def missing_dataset(split="test"):

        raise FileNotFoundError(
            "Missing tariff dataset."
        )

    monkeypatch.setattr(
        tariff_service,
        "load_tariff_data",
        missing_dataset
    )

    response = energy_client.get(
        TARIFF_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 503


def test_incomplete_tariff_schedule(
    energy_client,
    energy_mock_tariffs,
    monkeypatch
):

    incomplete = energy_mock_tariffs.iloc[1:].copy()

    monkeypatch.setattr(
        tariff_service,
        "load_tariff_data",
        lambda split="test": incomplete
    )

    response = energy_client.get(
        TARIFF_URL,
        {"forecast_date": FORECAST_DATE}
    )

    assert response.status_code == 503


def test_unsupported_tariff_method(
    energy_client
):

    response = energy_client.post(
        TARIFF_URL,
        {},
        format="json"
    )

    assert response.status_code == 405


# ==================================================
# 6. REAL DATASET INTEGRATION
# ==================================================

def test_real_tariff_schedule(
    energy_client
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
        BASE_URL + f"{household_id}/tariff/",
        {"forecast_date": forecast_date}
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert len(result["intervals"]) == 48

    assert len(result["prices"]) == 48

    assert result["tariff_type"] in (
        "Std",
        "ToU"
    )

    assert all(
        price >= 0 for price in result["prices"]
    )