import math

from unittest.mock import Mock

import pytest

from django.contrib.auth import get_user_model

from rest_framework.test import APIClient

from services import recommendation_service
from services import household_service


BASE_URL = "/api/energy/households/"

RECOMMENDATION_URL = (
    BASE_URL + "TEST002/recommendations/"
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

        "model": "baseline",

        "split": "test",

        "include_classification": False,

        **overrides
    }


# ==================================================
# 1. AUTHENTICATION
# ==================================================

def test_recommendation_requires_authentication():

    response = APIClient().post(

        RECOMMENDATION_URL,

        build_request(),

        format="json"
    )

    assert response.status_code == 403


def test_recommendation_requires_csrf(db):

    user = get_user_model().objects.create_user(
        username="recommendation_csrf_user",
        password="TestPassword123!"
    )

    client = APIClient(
        enforce_csrf_checks=True
    )

    client.force_login(user)

    response = client.post(
        RECOMMENDATION_URL,
        build_request(),
        format="json"
    )

    assert response.status_code == 403


# ==================================================
# 2. SERVICE INTEGRATION
# ==================================================

def test_recommendation_service_parameters(
    energy_client,
    monkeypatch
):

    mocked = Mock(return_value={})

    monkeypatch.setattr(
        recommendation_service,
        "generate_recommendations",
        mocked
    )

    response = energy_client.post(
        RECOMMENDATION_URL,
        build_request(daily_budget=2.0),
        format="json"
    )

    assert response.status_code == 200

    mocked.assert_called_once_with(

        household_id="TEST002",

        forecast_date=FORECAST_DATE,

        model="baseline",

        split="test",

        daily_budget_gbp=2.0,

        include_classification=False,

        flexible_appliance_available=False,

        appliance=None
    )


@pytest.mark.parametrize(
    "model",
    ["baseline", "cnn", "random_forest"]
)
def test_recommendation_model_selection(
    energy_client,
    monkeypatch,
    model
):

    mocked = Mock(return_value={})

    monkeypatch.setattr(
        recommendation_service,
        "generate_recommendations",
        mocked
    )

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(model=model),

        format="json"
    )

    assert response.status_code == 200

    assert mocked.call_args.kwargs[
        "model"
    ] == model


# ==================================================
# 3. BUDGET REASONING
# ==================================================

def test_daily_budget_exceeded(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(daily_budget=1.0),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result[
        "predicted_daily_cost_gbp"
    ] == pytest.approx(2.4)

    assert result["daily_budget_gbp"] == 1.0

    inferred_facts = result["reasoning"]["inferred_facts"]

    assert "budget_warning" in inferred_facts

    assert "prioritise_cost_reduction" in inferred_facts

    assert "load_shifting_opportunity" in inferred_facts


def test_daily_budget_within_limit(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(daily_budget=5.0),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert "budget_status_acceptable" in (
        result["reasoning"]["inferred_facts"]
    )


def test_no_daily_budget(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["daily_budget_gbp"] is None

    assert "budget_status_acceptable" not in (
        result["reasoning"]["inferred_facts"]
    )


# ==================================================
# 4. CLASSIFICATION COMPATIBILITY
# ==================================================

def test_classification_disabled(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history,
    monkeypatch
):

    mocked_classifier = Mock()

    monkeypatch.setattr(
        recommendation_service,
        "classify_household",
        mocked_classifier
    )

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(
            include_classification=False
        ),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result[
        "classification_enabled"
    ] is False

    assert result["classification"] is None

    mocked_classifier.assert_not_called()


# ==================================================
# 5. APPLIANCE OPTIMISATION
# ==================================================

def test_recommendation_with_appliance(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(
            daily_budget=1.0,
            flexible_appliance_available=True,
            appliance=VALID_APPLIANCE
        ),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    schedule = result["appliance_schedule"]

    assert schedule is not None

    assert schedule[
        "potential_saving_gbp"
    ] == pytest.approx(0.3)

    assert "recommend_appliance_rescheduling" in (
        result["reasoning"]["inferred_facts"]
    )


def test_restricted_appliance_recommendations(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    appliance = {

        **VALID_APPLIANCE,

        "earliest_start": 24,

        "latest_finish": 26
    }

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(
            daily_budget=1.0,
            flexible_appliance_available=True,
            appliance=appliance
        ),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["appliance_schedule"][
        "potential_saving_gbp"
    ] == pytest.approx(0.0)

    assert "recommend_appliance_rescheduling" not in (
        result["reasoning"]["inferred_facts"]
    )


def test_appliance_savings_not_subtracted(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(
            flexible_appliance_available=True,
            appliance=VALID_APPLIANCE
        ),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result[
        "predicted_daily_cost_gbp"
    ] == pytest.approx(2.4)

    assert result["appliance_schedule"][
        "potential_saving_gbp"
    ] == pytest.approx(0.3)


# ==================================================
# 6. REASONING TRACE
# ==================================================

def test_reasoning_trace(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(daily_budget=1.0),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    reasoning = result["reasoning"]

    assert reasoning[
        "number_of_rules_fired"
    ] > 0

    assert reasoning["iterations"] >= 1

    assert reasoning["rules_fired"]

    assert result[
        "number_of_recommendations"
    ] == len(result["recommendations"])


def test_recommendations_are_explainable(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(daily_budget=1.0),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    inferred = set(
        result["reasoning"]["inferred_facts"]
    )

    for recommendation in result["recommendations"]:

        assert recommendation["fact"] in inferred

        assert recommendation["title"]

        assert recommendation["message"]

        assert recommendation["severity"] in (
            "warning",
            "success",
            "info"
        )


# ==================================================
# 7. INVALID REQUESTS
# ==================================================

@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "both"},
        {"model": "unknown"},
        {"daily_budget": -1},
        {"daily_budget": True},
        {"split": "invalid"},
        {"forecast_date": "2013-02-30"},
        {"include_classification": "invalid"},
        {"flexible_appliance_available": "invalid"},
        {"appliance": VALID_APPLIANCE}
    ]
)
def test_invalid_recommendation_request(
    energy_client,
    monkeypatch,
    overrides
):

    mocked = Mock()

    monkeypatch.setattr(
        recommendation_service,
        "generate_recommendations",
        mocked
    )

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(**overrides),

        format="json"
    )

    assert response.status_code == 400

    mocked.assert_not_called()


def test_invalid_recommendation_body(
    energy_client
):

    response = energy_client.post(
        RECOMMENDATION_URL,
        [],
        format="json"
    )

    assert response.status_code == 400


def test_missing_recommendation_date(
    energy_client
):

    response = energy_client.post(
        RECOMMENDATION_URL,
        {},
        format="json"
    )

    assert response.status_code == 400


# ==================================================
# 8. DATA AVAILABILITY
# ==================================================

def test_unknown_recommendation_household(
    energy_client,
    energy_mock_tariffs,
    energy_mock_history
):

    response = energy_client.post(

        BASE_URL + "UNKNOWN/recommendations/",

        build_request(),

        format="json"
    )

    assert response.status_code == 404


def test_recommendation_service_unavailable(
    energy_client,
    monkeypatch
):

    mocked = Mock(
        side_effect=FileNotFoundError(
            "Required artifact unavailable."
        )
    )

    monkeypatch.setattr(
        recommendation_service,
        "generate_recommendations",
        mocked
    )

    response = energy_client.post(

        RECOMMENDATION_URL,

        build_request(),

        format="json"
    )

    assert response.status_code == 503


def test_unsupported_recommendation_method(
    energy_client
):

    response = energy_client.get(
        RECOMMENDATION_URL
    )

    assert response.status_code == 405


# ==================================================
# 9. REAL AI PIPELINE INTEGRATION
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["baseline", "cnn", "random_forest"]
)
def test_real_intelligent_recommendations(
    energy_client,
    model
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

    response = energy_client.post(

        BASE_URL
        + f"{household_id}/recommendations/",

        build_request(

            forecast_date=forecast_date,

            model=model,

            daily_budget=2.0,

            include_classification=True
        ),

        format="json"
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["household_id"] == household_id

    assert result["forecast_date"] == forecast_date

    assert result["model"] == model

    assert result["classification_enabled"] is True

    assert len(
        result["classification"]["intervals"]
    ) == 48

    evidence = result["evidence"][
        "classification"
    ]

    assert (

        evidence["total_agreement_intervals"]

        + evidence["total_disagreement_intervals"]

    ) == 48

    assert len(
        evidence["interval_comparison"]
    ) == 48

    assert math.isfinite(
        result["predicted_daily_cost_gbp"]
    )

    assert result["predicted_daily_cost_gbp"] >= 0

    assert result[
        "number_of_recommendations"
    ] == len(result["recommendations"])

    assert "reasoning" in result