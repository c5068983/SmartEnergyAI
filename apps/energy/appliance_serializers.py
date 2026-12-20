from collections.abc import Mapping

from rest_framework import serializers

from apps.common.serializers import ForecastDateSerializer

from apps.common.validators import (
    validate_finite_nonnegative
)


# ==================================================
# 1. REUSABLE APPLIANCE PARAMETERS
# ==================================================

class ApplianceParametersSerializer(
    serializers.Serializer
):

    appliance_name = serializers.CharField(
        max_length=100
    )

    energy_kwh = serializers.FloatField(
        validators=[
            validate_finite_nonnegative
        ]
    )

    duration_intervals = serializers.IntegerField(
        min_value=1,
        max_value=48
    )

    original_start = serializers.IntegerField(
        min_value=0,
        max_value=47
    )

    earliest_start = serializers.IntegerField(
        min_value=0,
        max_value=47,
        default=0
    )

    latest_finish = serializers.IntegerField(
        min_value=1,
        max_value=48,
        default=48
    )


    # Reject unsupported parameters and Boolean energy.
    def to_internal_value(self, data):

        if isinstance(data, Mapping):

            unsupported = set(data) - set(self.fields)

            if unsupported:

                raise serializers.ValidationError({
                    key: ["Unsupported appliance parameter."]
                    for key in sorted(unsupported)
                })

            if isinstance(data.get("energy_kwh"), bool):

                raise serializers.ValidationError({
                    "energy_kwh": [
                        "Energy consumption must be numerical."
                    ]
                })

        return super().to_internal_value(data)


    # Energy consumption must be strictly positive.
    def validate_energy_kwh(self, value):

        if value <= 0:

            raise serializers.ValidationError(
                "Appliance energy must be greater than zero."
            )

        return value


    # Validate all scheduling constraints together.
    def validate(self, attrs):

        duration = attrs["duration_intervals"]

        original = attrs["original_start"]

        earliest = attrs["earliest_start"]

        latest = attrs["latest_finish"]

        if earliest >= latest:

            raise serializers.ValidationError(
                "Earliest start must precede latest finish."
            )

        if earliest + duration > latest:

            raise serializers.ValidationError(
                "The appliance cycle cannot fit "
                "within the permitted operating hours."
            )

        if original + duration > 48:

            raise serializers.ValidationError(
                "The original appliance cycle "
                "cannot extend beyond midnight."
            )

        if original < earliest:

            raise serializers.ValidationError(
                "Original start must not precede "
                "the earliest permitted start."
            )

        if original + duration > latest:

            raise serializers.ValidationError(
                "Original cycle must finish within "
                "the permitted operating hours."
            )

        return attrs


# ==================================================
# 2. COMPLETE APPLIANCE API REQUEST
# ==================================================

class ApplianceRequestSerializer(
    ForecastDateSerializer
):

    appliance = ApplianceParametersSerializer()