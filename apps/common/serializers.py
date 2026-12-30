"""Shared API validators and request serializers."""

import math
import re
from datetime import date

from rest_framework import serializers
from rest_framework.exceptions import ValidationError

SUPPORTED_SPLITS = ("train", "validation", "test")
SINGLE_FORECAST_MODELS = ("baseline", "random_forest", "cnn")
FORECAST_MODELS = (*SINGLE_FORECAST_MODELS, "both")


# Validate household identifiers before accessing datasets.
def validate_household_id(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValidationError("Invalid household identifier.")
    return value


def validate_forecast_date(value):
    """Require a valid calendar date in YYYY-MM-DD format."""
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValidationError("Forecast date must use YYYY-MM-DD format.")

    try:
        date.fromisoformat(value)
    except ValueError as error:
        raise ValidationError("Forecast date must be a valid calendar date.") from error

    return value


def validate_finite_nonnegative(value):
    """Reject invalid numerical values and negative budgets."""
    if not math.isfinite(value):
        raise ValidationError("Value must be finite.")
    if value < 0:
        raise ValidationError("Value cannot be negative.")
    return value


# Serializer inheritance avoids repeated field definitions.
class DatasetQuerySerializer(serializers.Serializer):
    split = serializers.ChoiceField(choices=SUPPORTED_SPLITS, default="test")


class HouseholdQuerySerializer(DatasetQuerySerializer):
    household_id = serializers.CharField(max_length=64, validators=[validate_household_id])


class ForecastDateSerializer(HouseholdQuerySerializer):
    forecast_date = serializers.CharField(max_length=10, validators=[validate_forecast_date])


class ForecastRequestSerializer(ForecastDateSerializer):
    model = serializers.ChoiceField(choices=FORECAST_MODELS, default="cnn")


class SingleModelRequestSerializer(ForecastRequestSerializer):
    model = serializers.ChoiceField(choices=SINGLE_FORECAST_MODELS, default="cnn")


class RecommendationRequestSerializer(SingleModelRequestSerializer):
    daily_budget = serializers.FloatField(
        required=False, allow_null=True, default=None,
        validators=[validate_finite_nonnegative],
    )
    include_classification = serializers.BooleanField(default=True)
