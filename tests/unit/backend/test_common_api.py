import pytest

from rest_framework.exceptions import (
    ValidationError,
    NotFound
)

from apps.common.responses import (
    success_response,
    error_response
)

from apps.common.exceptions import (
    api_exception_handler,
    ServiceUnavailable
)

from apps.common.serializers import (
    DatasetQuerySerializer,
    HouseholdQuerySerializer,
    ForecastDateSerializer,
    ForecastRequestSerializer,
    SingleModelRequestSerializer,
    RecommendationRequestSerializer
)


VALID_REQUEST = {
    "household_id": "MAC000048",
    "forecast_date": "2013-11-08"
}


# ================================================
# API RESPONSES
# ================================================


def test_success_response():

    response = success_response(
        data={"value": 10}
    )

    assert response.status_code == 200
    assert response.data["status"] == "success"
    assert response.data["data"] == {"value": 10}


def test_success_response_message():

    response = success_response(
        message="Completed successfully."
    )

    assert response.data["message"] == (
        "Completed successfully."
    )


def test_custom_success_status():

    response = success_response(
        status_code=201
    )

    assert response.status_code == 201


def test_error_response():

    response = error_response(
        message="Invalid request."
    )

    assert response.status_code == 400
    assert response.data["status"] == "error"
    assert response.data["message"] == "Invalid request."


def test_error_response_details():

    response = error_response(
        message="Validation failed.",
        errors={"model": ["Invalid model."]}
    )

    assert "model" in response.data["errors"]


def test_custom_error_status():

    response = error_response(
        message="Not found.",
        status_code=404
    )

    assert response.status_code == 404


# ================================================
# EXCEPTION HANDLING
# ================================================


def test_validation_exception():

    response = api_exception_handler(
        ValidationError({
            "model": ["Invalid model."]
        }),
        {}
    )

    assert response.status_code == 400
    assert response.data["status"] == "error"
    assert "model" in response.data["errors"]


def test_not_found_exception():

    response = api_exception_handler(
        NotFound(),
        {}
    )

    assert response.status_code == 404
    assert response.data["status"] == "error"


def test_service_unavailable_exception():

    response = api_exception_handler(
        ServiceUnavailable(),
        {}
    )

    assert response.status_code == 503
    assert response.data["status"] == "error"


def test_unexpected_exception():

    response = api_exception_handler(
        RuntimeError("Unexpected failure."),
        {}
    )

    assert response is None


# ================================================
# DATASET VALIDATION
# ================================================


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_valid_dataset_split(split):

    serializer = DatasetQuerySerializer(
        data={"split": split}
    )

    assert serializer.is_valid()
    assert serializer.validated_data["split"] == split


def test_default_dataset_split():

    serializer = DatasetQuerySerializer(data={})

    assert serializer.is_valid()
    assert serializer.validated_data["split"] == "test"


@pytest.mark.parametrize(
    "split",
    ["unknown", "production", ""]
)
def test_invalid_dataset_split(split):

    serializer = DatasetQuerySerializer(
        data={"split": split}
    )

    assert not serializer.is_valid()
    assert "split" in serializer.errors


# ================================================
# HOUSEHOLD VALIDATION
# ================================================


def test_valid_household():

    serializer = HouseholdQuerySerializer(
        data={"household_id": "MAC000048"}
    )

    assert serializer.is_valid()


@pytest.mark.parametrize(
    "household_id",
    ["", "../data", "MAC 001", "A" * 65]
)
def test_invalid_household(household_id):

    serializer = HouseholdQuerySerializer(
        data={"household_id": household_id}
    )

    assert not serializer.is_valid()
    assert "household_id" in serializer.errors


def test_missing_household():

    serializer = HouseholdQuerySerializer(data={})

    assert not serializer.is_valid()


# ================================================
# DATE VALIDATION
# ================================================


@pytest.mark.parametrize(
    "forecast_date",
    [
        "2013-01-01",
        "2013-12-31",
        "2024-02-29"
    ]
)
def test_valid_forecast_date(forecast_date):

    serializer = ForecastDateSerializer(
        data={
            **VALID_REQUEST,
            "forecast_date": forecast_date
        }
    )

    assert serializer.is_valid()


@pytest.mark.parametrize(
    "forecast_date",
    [
        "",
        "invalid-date",
        "2013-02-30",
        "2013-13-01",
        "08-11-2013",
        "2013-1-01",
        "20131108"
    ]
)
def test_invalid_forecast_date(forecast_date):

    serializer = ForecastDateSerializer(
        data={
            **VALID_REQUEST,
            "forecast_date": forecast_date
        }
    )

    assert not serializer.is_valid()
    assert "forecast_date" in serializer.errors


# ================================================
# MODEL VALIDATION
# ================================================


@pytest.mark.parametrize(
    "model",
    [
        "baseline",
        "random_forest",
        "cnn",
        "both"
    ]
)
def test_valid_forecasting_model(model):

    serializer = ForecastRequestSerializer(
        data={
            **VALID_REQUEST,
            "model": model
        }
    )

    assert serializer.is_valid()

    assert serializer.validated_data["model"] == model


def test_default_forecasting_model():

    serializer = ForecastRequestSerializer(
        data=VALID_REQUEST
    )

    assert serializer.is_valid()
    assert serializer.validated_data["model"] == "cnn"


@pytest.mark.parametrize(
    "model",
    ["unknown", "gradient_boosting", ""]
)
def test_invalid_forecasting_model(model):

    serializer = ForecastRequestSerializer(
        data={
            **VALID_REQUEST,
            "model": model
        }
    )

    assert not serializer.is_valid()
    assert "model" in serializer.errors


def test_single_model_rejects_both():

    serializer = SingleModelRequestSerializer(
        data={
            **VALID_REQUEST,
            "model": "both"
        }
    )

    assert not serializer.is_valid()


# ================================================
# RECOMMENDATION VALIDATION
# ================================================


@pytest.mark.parametrize(
    "budget",
    [0, 0.5, 2.0, 10.0, None]
)
def test_valid_daily_budget(budget):

    serializer = RecommendationRequestSerializer(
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
        "invalid"
    ]
)
def test_invalid_daily_budget(budget):

    serializer = RecommendationRequestSerializer(
        data={
            **VALID_REQUEST,
            "daily_budget": budget
        }
    )

    assert not serializer.is_valid()
    assert "daily_budget" in serializer.errors


def test_default_recommendation_parameters():

    serializer = RecommendationRequestSerializer(
        data=VALID_REQUEST
    )

    assert serializer.is_valid()

    result = serializer.validated_data

    assert result["model"] == "cnn"
    assert result["split"] == "test"
    assert result["daily_budget"] is None
    assert result["include_classification"] is True


def test_classification_disabled():

    serializer = RecommendationRequestSerializer(
        data={
            **VALID_REQUEST,
            "include_classification": False
        }
    )

    assert serializer.is_valid()

    assert (
        serializer.validated_data["include_classification"]
        is False
    )