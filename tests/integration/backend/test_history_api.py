import pytest

from django.contrib.auth import get_user_model

from rest_framework.test import APIClient

from apps.accounts.models import UserPreference


URL = "/api/auth/preferences/"


def test_preferences_require_authentication():

    response = APIClient().get(URL)

    assert response.status_code == 403


def test_default_preferences(energy_client):

    response = energy_client.get(URL)

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["preferred_model"] == "cnn"

    assert result["preferred_split"] == "test"

    assert result["daily_budget"] is None

    assert result["include_classification"] is True

    assert UserPreference.objects.count() == 0


def test_update_preferences(energy_client):

    response = energy_client.patch(

        URL,

        {
            "preferred_model": "random_forest",
            "preferred_household": "MAC000048",
            "daily_budget": 2.0,
            "include_classification": False
        },

        format="json"
    )

    assert response.status_code == 200

    preference = UserPreference.objects.get(
        user__username="energy_api_user"
    )

    assert preference.preferred_model == "random_forest"

    assert preference.preferred_household == "MAC000048"

    assert preference.daily_budget == 2.0

    assert preference.include_classification is False


def test_preferences_persist(energy_client):

    energy_client.patch(
        URL,
        {"daily_budget": 3.0},
        format="json"
    )

    response = energy_client.get(URL)

    assert response.json()["data"][
        "daily_budget"
    ] == 3.0


def test_partial_preference_update(energy_client):

    energy_client.patch(

        URL,

        {
            "preferred_model": "random_forest",
            "daily_budget": 2.0
        },

        format="json"
    )

    response = energy_client.patch(

        URL,

        {"daily_budget": 4.0},

        format="json"
    )

    result = response.json()["data"]

    assert result["daily_budget"] == 4.0

    assert result[
        "preferred_model"
    ] == "random_forest"


@pytest.mark.parametrize(
    "payload",
    [
        {"preferred_model": "both"},
        {"preferred_model": "unknown"},
        {"preferred_split": "invalid"},
        {"daily_budget": -1},
        {"daily_budget": True},
        {"daily_budget": "invalid"},
        {"preferred_household": "../data"},
        {"include_classification": "invalid"}
    ]
)
def test_invalid_preferences(
    energy_client,
    payload
):

    response = energy_client.patch(
        URL,
        payload,
        format="json"
    )

    assert response.status_code == 400

    assert UserPreference.objects.count() == 0


def test_preferences_user_isolation(energy_client):

    other_user = get_user_model().objects.create_user(
        username="other_preference_user",
        password="TestPassword123!"
    )

    other_preference = UserPreference.objects.create(
        user=other_user,
        daily_budget=10.0
    )

    energy_client.patch(
        URL,
        {"daily_budget": 2.0},
        format="json"
    )

    other_preference.refresh_from_db()

    assert other_preference.daily_budget == 10.0

    response = energy_client.get(URL)

    assert response.json()["data"][
        "daily_budget"
    ] == 2.0


def test_preferences_csrf_required(db):

    user = get_user_model().objects.create_user(
        username="preferences_csrf_user",
        password="TestPassword123!"
    )

    client = APIClient(
        enforce_csrf_checks=True
    )

    client.force_login(user)

    response = client.patch(
        URL,
        {"daily_budget": 2.0},
        format="json"
    )

    assert response.status_code == 403


def test_unsupported_preferences_method(
    energy_client
):

    response = energy_client.delete(URL)

    assert response.status_code == 405