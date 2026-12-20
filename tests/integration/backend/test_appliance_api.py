from unittest.mock import Mock

import pytest

from django.contrib.auth import get_user_model

from rest_framework.test import APIClient

from services import appliance_service
from services import household_service


BASE_URL = "/api/energy/households/"

APPLIANCE_URL = (
    BASE_URL + "TEST002/appliance/optimise/"
)

FORECAST_DATE = "2013-11-14"


VALID_APPLIANCE = {

    "appliance_name": "Washing Machine",

    "energy_kwh": 1.0,

    "duration_intervals": 2,

    "original_start": 24,

    "earliest_start": 0,

    "latest_finish": 48
}


def build_request(**overrides):

    return {
        "forecast_date": FORECAST_DATE,
        "split": "test",
        "appliance": {
            **VALID_APPLIANCE,
            **overrides
        }
    }


# ==================================================
# 1. AUTHENTICATION AND SECURITY
# ==================================================

def test_appliance_requires_authentication():

    response = APIClient().post(
        APPLIANCE_URL,
        build_request(),
        format="json"
    )

    assert response.status_code == 403


def test_appliance_requires_csrf(db):

    user = get_user_model().objects.create_user(
        username="appliance_csrf_user",
        password="TestPassword123!"
    )

    client = APIClient(
        enforce_csrf_checks=True
    )

    client.force_login(user)

    response = client.post(
        APPLIANCE_URL,
        build_request(),
        format="json"
    )

    assert response.status_code == 403


# ==================================================
# 2. APPLIANCE OPTIMISATION
# ==================================================

def test_successful_appliance_optimisation(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.post(
        APPLIANCE_URL,
        build_request(),
        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result[
        "appliance_name"
    ] == "Washing Machine"

    assert result[
        "feasible_alternative_schedule"
    ] is True

    assert result[
        "potential_saving_gbp"
    ] == pytest.approx(0.3)


def test_original_start_time(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.post(
        APPLIANCE_URL,
        build_request(),
        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["original_schedule"][
        "start_time"
    ] == "12:00"


def test_optimised_start_time(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.post(
        APPLIANCE_URL,
        build_request(),
        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["optimised_schedule"][
        "start_time"
    ] == "11:00"


def test_restricted_appliance_hours(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.post(
        APPLIANCE_URL,
        build_request(
            earliest_start=24,
            latest_finish=26
        ),
        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result[
        "potential_saving_gbp"
    ] == pytest.approx(0.0)

    assert result[
        "feasible_alternative_schedule"
    ] is False

    assert result["optimised_schedule"][
        "start_time"
    ] == "12:00"


def test_constant_tariff_appliance(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.post(
        BASE_URL + "TEST001/appliance/optimise/",
        build_request(),
        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result[
        "potential_saving_gbp"
    ] == pytest.approx(0.0)

    assert result[
        "feasible_alternative_schedule"
    ] is False


# ==================================================
# 3. ENERGY AND DURATION
# ==================================================

@pytest.mark.parametrize(
    "energy",
    [0.5, 1.0, 2.0, 3.0]
)
def test_appliance_energy_scaling(
    energy_client,
    energy_mock_tariffs,
    energy
):

    response = energy_client.post(
        APPLIANCE_URL,
        build_request(energy_kwh=energy),
        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result[
        "potential_saving_gbp"
    ] == pytest.approx(
        energy * 0.3
    )


# ==================================================
# 4. INVALID APPLIANCE REQUESTS
# ==================================================

@pytest.mark.parametrize(
    "overrides",
    [
        {"energy_kwh": 0},
        {"energy_kwh": -1},
        {"appliance_name": ""},
        {"duration_intervals": 0},
        {"duration_intervals": 49},
        {"original_start": -1},
        {"original_start": 48},
        {"earliest_start": 25},
        {"latest_finish": 25}
    ]
)
def test_invalid_appliance_request(
    energy_client,
    monkeypatch,
    overrides
):

    mocked = Mock()

    monkeypatch.setattr(
        appliance_service,
        "optimise_appliance_schedule",
        mocked
    )

    response = energy_client.post(
        APPLIANCE_URL,
        build_request(**overrides),
        format="json"
    )

    assert response.status_code == 400

    mocked.assert_not_called()


def test_missing_appliance_details(
    energy_client
):

    response = energy_client.post(
        APPLIANCE_URL,
        {"forecast_date": FORECAST_DATE},
        format="json"
    )

    assert response.status_code == 400


def test_invalid_request_body(
    energy_client
):

    response = energy_client.post(
        APPLIANCE_URL,
        [],
        format="json"
    )

    assert response.status_code == 400


def test_invalid_appliance_split(
    energy_client
):

    request = build_request()

    request["split"] = "unknown"

    response = energy_client.post(
        APPLIANCE_URL,
        request,
        format="json"
    )

    assert response.status_code == 400


def test_invalid_appliance_date(
    energy_client
):

    request = build_request()

    request["forecast_date"] = "invalid-date"

    response = energy_client.post(
        APPLIANCE_URL,
        request,
        format="json"
    )

    assert response.status_code == 400


# ==================================================
# 5. DATA AVAILABILITY
# ==================================================

def test_unknown_appliance_household(
    energy_client,
    energy_mock_tariffs
):

    response = energy_client.post(
        BASE_URL + "UNKNOWN/appliance/optimise/",
        build_request(),
        format="json"
    )

    assert response.status_code == 404


def test_appliance_tariff_unavailable(
    energy_client,
    monkeypatch
):

    mocked = Mock(
        side_effect=FileNotFoundError(
            "Tariff dataset unavailable."
        )
    )

    monkeypatch.setattr(
        appliance_service,
        "optimise_appliance_schedule",
        mocked
    )

    response = energy_client.post(
        APPLIANCE_URL,
        build_request(),
        format="json"
    )

    assert response.status_code == 503


def test_unsupported_appliance_method(
    energy_client
):

    response = energy_client.get(
        APPLIANCE_URL
    )

    assert response.status_code == 405


# ==================================================
# 6. REAL TARIFF DATASET INTEGRATION
# ==================================================

def test_real_appliance_optimisation(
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

    request = build_request()

    request["forecast_date"] = forecast_date

    response = energy_client.post(

        BASE_URL
        + f"{household_id}/appliance/optimise/",

        request,

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result[
        "potential_saving_gbp"
    ] >= 0

    assert "original_schedule" in result

    assert "optimised_schedule" in result