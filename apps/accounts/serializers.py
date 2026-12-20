from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import (
    validate_password,
)
from django.core.exceptions import ValidationError

from rest_framework import serializers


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

            raise serializers.ValidationError({
                "password": error.messages,
            }) from error

        return attrs

    def create(self, validated_data):

        return User.objects.create_user(
            **validated_data
        )


class LoginSerializer(serializers.Serializer):

    username = serializers.CharField(
        max_length=150
    )

    password = serializers.CharField(
        write_only=True,
        trim_whitespace=False,
        max_length=256,
    )