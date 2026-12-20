import pytest

from rest_framework.test import APIClient

from apps.energy.models import EnergyHistory


AUTH_URL = "/api/auth/"

ENERGY_URL = "/api/energy/"

ANALYTICS_URL = "/api/analytics/"


def get_csrf_token(client):

    response = client.get(
        AUTH_URL + "csrf/"
    )

    assert response.status_code == 200

    return response.json()["csrf_token"]


@pytest.mark.django_db
def test_complete_smartenergyai_user_journey():

    client = APIClient(
        enforce_csrf_checks=True
    )

    username = "smartenergyai_journey_user"

    password = "EnergyDemo!F7_2026"

    # ==================================================
    # 1. REGISTRATION
    # ==================================================

    csrf_token = get_csrf_token(client)

    response = client.post(

        AUTH_URL + "register/",

        {

            "username": username,

            "email": "journey@example.com",

            "password": password
        },

        format="json",

        HTTP_X_CSRFTOKEN=csrf_token
    )

    assert response.status_code == 201

    # ==================================================
    # 2. AUTHENTICATION
    # ==================================================

    csrf_token = get_csrf_token(client)

    response = client.post(

        AUTH_URL + "login/",

        {

            "username": username,

            "password": password
        },

        format="json",

        HTTP_X_CSRFTOKEN=csrf_token
    )

    assert response.status_code == 200

    # Obtain the current token after login rotation.
    csrf_token = get_csrf_token(client)

    response = client.get(
        AUTH_URL + "me/"
    )

    assert response.status_code == 200

    # ==================================================
    # 3. SELECT HOUSEHOLD
    # ==================================================

    response = client.get(

        ENERGY_URL + "households/",

        {"split": "test"}
    )

    assert response.status_code == 200

    households = response.json()["data"][
        "households"
    ]

    assert households

    household_id = households[0][
        "household_id"
    ]

    household_url = (

        ENERGY_URL

        + f"households/{household_id}/"
    )

    # ==================================================
    # 4. SELECT FORECAST DATE
    # ==================================================

    response = client.get(
        household_url + "dates/"
    )

    assert response.status_code == 200

    forecast_date = response.json()["data"][
        "available_dates"
    ][0]

    date_parameters = {

        "forecast_date": forecast_date,

        "split": "test"
    }

    # ==================================================
    # 5. SAVE USER PREFERENCES
    # ==================================================

    response = client.patch(

        AUTH_URL + "preferences/",

        {

            "preferred_model": "cnn",

            "preferred_household": household_id,

            "preferred_split": "test",

            "daily_budget": 2.0,

            "include_classification": True
        },

        format="json",

        HTTP_X_CSRFTOKEN=csrf_token
    )

    assert response.status_code == 200

    response = client.get(
        AUTH_URL + "preferences/"
    )

    assert response.json()["data"][
        "daily_budget"
    ] == 2.0

    # ==================================================
    # 6. HISTORICAL CONSUMPTION
    # ==================================================

    response = client.get(

        household_url + "history/",

        date_parameters
    )

    assert response.status_code == 200

    assert len(
        response.json()["data"]["history"]
    ) == 48

    # ==================================================
    # 7. FORECASTING
    # ==================================================

    response = client.get(

        household_url + "forecast/",

        {

            **date_parameters,

            "model": "both"
        }
    )

    assert response.status_code == 200

    forecasts = response.json()["data"][
        "forecasts"
    ]

    assert set(forecasts) == {
        "cnn",
        "random_forest"
    }

    # ==================================================
    # 8. TARIFF SCHEDULE
    # ==================================================

    response = client.get(

        household_url + "tariff/",

        date_parameters
    )

    assert response.status_code == 200

    assert len(
        response.json()["data"]["prices"]
    ) == 48

    # ==================================================
    # 9. ELECTRICITY COST ESTIMATION
    # ==================================================

    response = client.get(

        household_url + "cost/",

        {

            **date_parameters,

            "model": "both"
        }
    )

    assert response.status_code == 200

    estimates = response.json()["data"][
        "cost_estimates"
    ]

    assert set(estimates) == {
        "cnn",
        "random_forest"
    }

    for estimate in estimates.values():

        assert len(estimate["intervals"]) == 48

    # ==================================================
    # 10. GRADIENT BOOSTING CLASSIFICATION
    # ==================================================

    response = client.get(

        household_url + "classification/",

        date_parameters
    )

    assert response.status_code == 200

    classification = response.json()["data"]

    assert len(classification["intervals"]) == 48

    assert sum(
        classification["class_distribution"].values()
    ) == 48

    # ==================================================
    # 11. APPLIANCE OPTIMISATION
    # ==================================================

    appliance = {

        "appliance_name": "Washing Machine",

        "energy_kwh": 1.0,

        "duration_intervals": 2,

        "original_start": 10,

        "earliest_start": 0,

        "latest_finish": 48
    }

    response = client.post(

        household_url + "appliance/optimise/",

        {

            **date_parameters,

            "appliance": appliance
        },

        format="json",

        HTTP_X_CSRFTOKEN=csrf_token
    )

    assert response.status_code == 200

    assert response.json()["data"][
        "potential_saving_gbp"
    ] >= 0

    # ==================================================
    # 12. INTELLIGENT RECOMMENDATIONS
    # ==================================================

    response = client.post(

        household_url + "recommendations/",

        {

            **date_parameters,

            "model": "cnn",

            "daily_budget": 2.0,

            "include_classification": True,

            "flexible_appliance_available": True,

            "appliance": appliance,

            "save_history": True
        },

        format="json",

        HTTP_X_CSRFTOKEN=csrf_token
    )

    assert response.status_code == 200

    recommendation = response.json()["data"]

    assert recommendation[
        "classification_enabled"
    ] is True

    assert recommendation["appliance_schedule"]

    assert "reasoning" in recommendation

    recommendation_id = recommendation[
        "history_id"
    ]

    # ==================================================
    # 13. SAVE FORECAST
    # ==================================================

    response = client.post(

        household_url + "forecast/save/",

        {

            **date_parameters,

            "model": "cnn"
        },

        format="json",

        HTTP_X_CSRFTOKEN=csrf_token
    )

    assert response.status_code == 201

    forecast_id = response.json()["data"][
        "history_id"
    ]

    # ==================================================
    # 14. VERIFY SAVED HISTORY
    # ==================================================

    history_url = ENERGY_URL + "history/"

    response = client.get(history_url)

    assert response.status_code == 200

    assert response.json()["data"]["total"] == 2

    assert EnergyHistory.objects.filter(
        user__username=username
    ).count() == 2

    response = client.get(

        history_url

        + f"{recommendation_id}/"
    )

    assert response.status_code == 200

    assert "reasoning" in (
        response.json()["data"]["result"]
    )

    response = client.get(

        history_url

        + f"{forecast_id}/"
    )

    assert response.status_code == 200

    assert "forecasts" in (
        response.json()["data"]["result"]
    )

    # ==================================================
    # 15. ANALYTICS
    # ==================================================

    response = client.get(
        ANALYTICS_URL + "overview/"
    )

    assert response.status_code == 200

    analytics = response.json()["data"]

    assert "regression" in analytics

    assert "classification" in analytics

    # ==================================================
    # 16. DELETE SAVED FORECAST
    # ==================================================

    response = client.delete(

        history_url

        + f"{forecast_id}/",

        HTTP_X_CSRFTOKEN=csrf_token
    )

    assert response.status_code == 200

    assert not EnergyHistory.objects.filter(
        pk=forecast_id
    ).exists()

    # ==================================================
    # 17. LOGOUT
    # ==================================================

    response = client.post(

        AUTH_URL + "logout/",

        {},

        format="json",

        HTTP_X_CSRFTOKEN=csrf_token
    )

    assert response.status_code == 200

    # ==================================================
    # 18. VERIFY SESSION TERMINATION
    # ==================================================

    response = client.get(
        ENERGY_URL + "households/"
    )

    assert response.status_code == 403