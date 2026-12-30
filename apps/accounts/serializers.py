"""Account management serializers."""

from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from rest_framework import serializers
from collections.abc import Mapping
from apps.accounts.models import UserPreference
from apps.common.serializers import validate_household_id, validate_finite_nonnegative

User = get_user_model()


class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = [
            "id",
            "username",
            "email",
            "first_name",
            "last_name",
            "is_staff",
        ]
        read_only_fields = fields


class RegisterSerializer(serializers.ModelSerializer):
    email = serializers.EmailField(required=True)
    password = serializers.CharField(
        write_only=True,
        trim_whitespace=False,
        max_length=256,
    )

    class Meta:
        model = User
        fields = [
            "username",
            "email",
            "first_name",
            "last_name",
            "password",
        ]

    def validate(self, attrs):
        user = User(
            username=attrs["username"],
            email=attrs["email"],
            first_name=attrs.get("first_name", ""),
            last_name=attrs.get("last_name", ""),
        )
        try:
            validate_password(
                attrs["password"],
                user=user,
            )
        except ValidationError as error:
            raise serializers.ValidationError(
                {
                    "password": error.messages,
                }
            ) from error
        return attrs

    def create(self, validated_data):
        return User.objects.create_user(**validated_data)


class LoginSerializer(serializers.Serializer):
    username = serializers.CharField(max_length=150)
    password = serializers.CharField(
        write_only=True,
        trim_whitespace=False,
        max_length=256,
    )


class UserPreferenceSerializer(serializers.ModelSerializer):
    preferred_household = serializers.CharField(
        max_length=64, allow_blank=True, required=False, validators=[validate_household_id]
    )
    daily_budget = serializers.FloatField(required=False, allow_null=True, validators=[validate_finite_nonnegative])

    class Meta:
        model = UserPreference
        fields = [
            "preferred_model",
            "preferred_household",
            "preferred_split",
            "daily_budget",
            "include_classification",
            "updated_at",
        ]
        read_only_fields = ["updated_at"]

    def to_internal_value(self, data):
        if isinstance(data, Mapping):
            if isinstance(data.get("daily_budget"), bool):
                raise serializers.ValidationError({"daily_budget": ["Daily budget must be numerical."]})
        return super().to_internal_value(data)
