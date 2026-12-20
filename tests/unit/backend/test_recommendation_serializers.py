import pytest

from apps.energy.recommendation_serializers import (
    EnergyRecommendationSerializer
)


VALID_REQUEST = {
    "household_id": "TEST001",
    "forecast_date": "2013-11-14"
}


VALID_APPLIANCE = {
    "appliance_name": "Washing Machine",
    "energy_kwh": 1.0,
    "duration_intervals": 2,
    "original_start": 24,
    "earliest_start": 0,
    "latest_finish": 48
}


# ==================================================
# 1. DEFAULT PARAMETERS
# ==================================================

def test_recommendation_defaults():

    serializer = EnergyRecommendationSerializer(
        data=VALID_REQUEST
    )

    assert serializer.is_valid()

    result = serializer.validated_data

    assert result["model"] == "cnn"

    assert result["split"] == "test"

    assert result["daily_budget"] is None

    assert result["include_classification"] is True

    assert result[
        "flexible_appliance_available"
    ] is False

    assert result["appliance"] is None


# ==================================================
# 2. FORECAST MODEL SELECTION
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["baseline", "cnn", "random_forest"]
)
def test_valid_recommendation_model(model):

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "model": model
        }
    )

    assert serializer.is_valid()


@pytest.mark.parametrize(
    "model",
    ["both", "unknown", "gradient_boosting"]
)
def test_invalid_recommendation_model(model):

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "model": model
        }
    )

    assert not serializer.is_valid()


# ==================================================
# 3. BUDGET VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "budget",
    [0, 0.5, 2.0, 10.0, None]
)
def test_valid_recommendation_budget(budget):

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "daily_budget": budget
        }
    )

    assert serializer.is_valid()


@pytest.mark.parametrize(
    "budget",
    [
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "invalid"
    ]
)
def test_invalid_recommendation_budget(budget):

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "daily_budget": budget
        }
    )

    assert not serializer.is_valid()


# ==================================================
# 4. CLASSIFICATION
# ==================================================

@pytest.mark.parametrize(
    "enabled",
    [True, False]
)
def test_classification_selection(enabled):

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "include_classification": enabled
        }
    )

    assert serializer.is_valid()

    assert serializer.validated_data[
        "include_classification"
    ] is enabled


# ==================================================
# 5. APPLIANCE INTEGRATION
# ==================================================

def test_recommendation_with_appliance():

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "flexible_appliance_available": True,
            "appliance": VALID_APPLIANCE
        }
    )

    assert serializer.is_valid()


def test_appliance_requires_flexibility():

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "flexible_appliance_available": False,
            "appliance": VALID_APPLIANCE
        }
    )

    assert not serializer.is_valid()


def test_flexible_appliance_without_details():

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "flexible_appliance_available": True
        }
    )

    assert serializer.is_valid()


def test_invalid_nested_appliance():

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "flexible_appliance_available": True,
            "appliance": {
                **VALID_APPLIANCE,
                "energy_kwh": -1
            }
        }
    )

    assert not serializer.is_valid()


def test_null_appliance():

    serializer = EnergyRecommendationSerializer(
        data={
            **VALID_REQUEST,
            "appliance": None
        }
    )

    assert serializer.is_valid()