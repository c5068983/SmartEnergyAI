"""Consolidated energy application serializers."""

from collections.abc import Mapping
from rest_framework import serializers
from apps.common.serializers import ForecastDateSerializer
from apps.common.serializers import validate_finite_nonnegative
from apps.common.serializers import RecommendationRequestSerializer
from apps.energy.models import EnergyHistory


# 1. REUSABLE APPLIANCE PARAMETERS
class ApplianceParametersSerializer(serializers.Serializer):
    appliance_name = serializers.CharField(max_length=100)
    energy_kwh = serializers.FloatField(validators=[validate_finite_nonnegative])
    duration_intervals = serializers.IntegerField(min_value=1, max_value=48)
    original_start = serializers.IntegerField(min_value=0, max_value=47)
    earliest_start = serializers.IntegerField(min_value=0, max_value=47, default=0)
    latest_finish = serializers.IntegerField(min_value=1, max_value=48, default=48)

    # Reject unsupported parameters and Boolean energy.
    def to_internal_value(self, data):
        if isinstance(data, Mapping):
            unsupported = set(data) - set(self.fields)
            if unsupported:
                raise serializers.ValidationError(
                    {key: ["Unsupported appliance parameter."] for key in sorted(unsupported)}
                )
            if isinstance(data.get("energy_kwh"), bool):
                raise serializers.ValidationError({"energy_kwh": ["Energy consumption must be numerical."]})
        return super().to_internal_value(data)

    # Energy consumption must be strictly positive.
    def validate_energy_kwh(self, value):
        if value <= 0:
            raise serializers.ValidationError("Appliance energy must be greater than zero.")
        return value

    # Validate all scheduling constraints together.
    def validate(self, attrs):
        duration = attrs["duration_intervals"]
        original = attrs["original_start"]
        earliest = attrs["earliest_start"]
        latest = attrs["latest_finish"]
        if earliest >= latest:
            raise serializers.ValidationError("Earliest start must precede latest finish.")
        if earliest + duration > latest:
            raise serializers.ValidationError("The appliance cycle cannot fit within the permitted operating hours.")
        if original + duration > 48:
            raise serializers.ValidationError("The original appliance cycle cannot extend beyond midnight.")
        if original < earliest:
            raise serializers.ValidationError("Original start must not precede the earliest permitted start.")
        if original + duration > latest:
            raise serializers.ValidationError("Original cycle must finish within the permitted operating hours.")
        return attrs


# 2. COMPLETE APPLIANCE API REQUEST
class ApplianceRequestSerializer(ForecastDateSerializer):
    appliance = ApplianceParametersSerializer()


# INTELLIGENT ENERGY RECOMMENDATION REQUEST
class EnergyRecommendationSerializer(RecommendationRequestSerializer):
    flexible_appliance_available = serializers.BooleanField(default=False)
    appliance = ApplianceParametersSerializer(required=False, allow_null=True, default=None)
    save_history = serializers.BooleanField(default=False)

    # Reject Boolean values as numerical budgets.
    def to_internal_value(self, data):
        if isinstance(data, Mapping):
            if isinstance(data.get("daily_budget"), bool):
                raise serializers.ValidationError({"daily_budget": ["Daily budget must be numerical."]})
        return super().to_internal_value(data)

    # Appliance optimisation requires explicit flexibility.
    def validate(self, attrs):
        appliance = attrs.get("appliance")
        flexible = attrs["flexible_appliance_available"]
        if appliance is not None and not flexible:
            raise serializers.ValidationError(
                {"flexible_appliance_available": ["Confirm appliance flexibility before requesting optimisation."]}
            )
        return attrs


class HistoryQuerySerializer(serializers.Serializer):
    kind = serializers.ChoiceField(choices=["forecast", "recommendation"], required=False)
    limit = serializers.IntegerField(min_value=1, max_value=100, default=20)
    offset = serializers.IntegerField(min_value=0, default=0)


class EnergyHistoryListSerializer(serializers.ModelSerializer):
    class Meta:
        model = EnergyHistory
        fields = ["id", "kind", "household_id", "forecast_date", "dataset_split", "model", "created_at"]
        read_only_fields = fields


class EnergyHistoryDetailSerializer(EnergyHistoryListSerializer):
    class Meta(EnergyHistoryListSerializer.Meta):
        fields = EnergyHistoryListSerializer.Meta.fields + ["parameters", "result"]
        read_only_fields = fields
