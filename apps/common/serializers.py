from rest_framework import serializers

from apps.common.validators import (
    validate_household_id,
    validate_forecast_date,
    validate_finite_nonnegative
)


SUPPORTED_SPLITS = (
    "train",
    "validation",
    "test"
)

FORECAST_MODELS = (
    "baseline",
    "random_forest",
    "cnn",
    "both"
)

SINGLE_FORECAST_MODELS = (
    "baseline",
    "random_forest",
    "cnn"
)


class DatasetQuerySerializer(serializers.Serializer):

    split = serializers.ChoiceField(
        choices=SUPPORTED_SPLITS,
        default="test"
    )


class HouseholdQuerySerializer(DatasetQuerySerializer):

    household_id = serializers.CharField(
        max_length=64,
        validators=[validate_household_id]
    )


class ForecastDateSerializer(HouseholdQuerySerializer):

    forecast_date = serializers.CharField(
        max_length=10,
        validators=[validate_forecast_date]
    )


class ForecastRequestSerializer(ForecastDateSerializer):

    model = serializers.ChoiceField(
        choices=FORECAST_MODELS,
        default="cnn"
    )


class SingleModelRequestSerializer(
    ForecastRequestSerializer
):

    model = serializers.ChoiceField(
        choices=SINGLE_FORECAST_MODELS,
        default="cnn"
    )


class RecommendationRequestSerializer(
    SingleModelRequestSerializer
):

    daily_budget = serializers.FloatField(
        required=False,
        allow_null=True,
        default=None,
        validators=[
            validate_finite_nonnegative
        ]
    )

    include_classification = serializers.BooleanField(
        default=True
    )