import math
import re

from datetime import date
from rest_framework.exceptions import ValidationError


def validate_household_id(value):
    """Validate the format of a household identifier."""

    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}",
        value
    ):
        raise ValidationError(
            "Invalid household identifier."
        )

    return value


def validate_forecast_date(value):
    """Validate a date in YYYY-MM-DD format."""

    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}",
        value
    ):
        raise ValidationError(
            "Forecast date must use YYYY-MM-DD format."
        )

    try:

        date.fromisoformat(value)

    except ValueError as error:

        raise ValidationError(
            "Forecast date must be a valid calendar date."
        ) from error

    return value


def validate_finite_nonnegative(value):
    """Reject negative, infinite and NaN numerical values."""

    if not math.isfinite(value):

        raise ValidationError(
            "Value must be finite."
        )

    if value < 0:

        raise ValidationError(
            "Value cannot be negative."
        )

    return value