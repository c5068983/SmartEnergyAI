from collections.abc import Mapping

from rest_framework import serializers

from apps.accounts.models import UserPreference

from apps.common.validators import (
    validate_household_id,
    validate_finite_nonnegative
)


class UserPreferenceSerializer(
    serializers.ModelSerializer
):

    preferred_household = serializers.CharField(

        max_length=64,

        allow_blank=True,

        required=False,

        validators=[validate_household_id]
    )

    daily_budget = serializers.FloatField(

        required=False,

        allow_null=True,

        validators=[
            validate_finite_nonnegative
        ]
    )

    class Meta:

        model = UserPreference

        fields = [

            "preferred_model",

            "preferred_household",

            "preferred_split",

            "daily_budget",

            "include_classification",

            "updated_at"
        ]

        read_only_fields = [
            "updated_at"
        ]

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