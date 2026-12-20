from collections.abc import Mapping

from rest_framework import serializers

from apps.common.serializers import (
    RecommendationRequestSerializer
)

from apps.energy.appliance_serializers import (
    ApplianceParametersSerializer
)


# ==================================================
# INTELLIGENT ENERGY RECOMMENDATION REQUEST
# ==================================================

class EnergyRecommendationSerializer(
    RecommendationRequestSerializer
):

    flexible_appliance_available = serializers.BooleanField(
        default=False
    )

    appliance = ApplianceParametersSerializer(
        required=False,
        allow_null=True,
        default=None
    )

    save_history = serializers.BooleanField(
        default=False
    )

    # Reject Boolean values as numerical budgets.
    def to_internal_value(self, data):

        if isinstance(data, Mapping):

            if isinstance(
                data.get("daily_budget"),
                bool
            ):

                raise serializers.ValidationError({
                    "daily_budget": [
                        "Daily budget must be numerical."
                    ]
                })

        return super().to_internal_value(data)

    # Appliance optimisation requires explicit flexibility.
    def validate(self, attrs):

        appliance = attrs.get("appliance")

        flexible = attrs[
            "flexible_appliance_available"
        ]

        if appliance is not None and not flexible:

            raise serializers.ValidationError({
                "flexible_appliance_available": [
                    "Confirm appliance flexibility "
                    "before requesting optimisation."
                ]
            })

        return attrs