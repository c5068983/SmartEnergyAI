"""Account management views."""

import json
from django.contrib.auth import authenticate, login, logout
from django.db import IntegrityError, transaction
from django.http import JsonResponse
from django.middleware.csrf import get_token
from django.views.decorators.cache import never_cache
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.http import require_GET, require_POST
from apps.accounts.serializers import UserSerializer, RegisterSerializer, LoginSerializer
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from apps.accounts.models import UserPreference
from apps.accounts.serializers import UserPreferenceSerializer
from apps.common.exceptions import success_response


# 1. JSON REQUEST VALIDATION
def parse_json(request):
    if request.content_type != "application/json":
        raise ValueError("Content-Type must be application/json.")
    try:
        data = json.loads(request.body)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError("Invalid JSON request.") from error
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    return data


# 2. CSRF TOKEN
@require_GET
@never_cache
def csrf_token(request):
    return JsonResponse(
        {
            "csrf_token": get_token(request),
        }
    )


# 3. USER REGISTRATION
@require_POST
@csrf_protect
@never_cache
def register_user(request):
    try:
        data = parse_json(request)
    except ValueError as error:
        return JsonResponse(
            {
                "status": "error",
                "message": str(error),
            },
            status=400,
        )
    serializer = RegisterSerializer(data=data)
    if not serializer.is_valid():
        return JsonResponse(
            {
                "status": "error",
                "errors": serializer.errors,
            },
            status=400,
        )
    try:
        with transaction.atomic():
            user = serializer.save()
    except IntegrityError:
        return JsonResponse(
            {
                "status": "error",
                "message": "Unable to create account.",
            },
            status=400,
        )
    return JsonResponse(
        {
            "status": "success",
            "message": "Account created successfully.",
            "user": UserSerializer(user).data,
        },
        status=201,
    )


# 4. USER LOGIN
@require_POST
@csrf_protect
@never_cache
def login_user(request):
    try:
        data = parse_json(request)
    except ValueError as error:
        return JsonResponse(
            {
                "status": "error",
                "message": str(error),
            },
            status=400,
        )
    serializer = LoginSerializer(data=data)
    if not serializer.is_valid():
        return JsonResponse(
            {
                "status": "error",
                "errors": serializer.errors,
            },
            status=400,
        )
    user = authenticate(
        request,
        username=serializer.validated_data["username"],
        password=serializer.validated_data["password"],
    )
    if user is None:
        return JsonResponse(
            {
                "status": "error",
                "message": "Invalid username or password.",
            },
            status=401,
        )
    login(request, user)
    return JsonResponse(
        {
            "status": "success",
            "message": "Login successful.",
            "user": UserSerializer(user).data,
            "csrf_token": get_token(request),
        }
    )


# 5. USER LOGOUT
@require_POST
@csrf_protect
@never_cache
def logout_user(request):
    logout(request)
    return JsonResponse(
        {
            "status": "success",
            "message": "Logout successful.",
        }
    )


# 6. CURRENT USER
@require_GET
@never_cache
def current_user(request):
    if not request.user.is_authenticated:
        return JsonResponse(
            {
                "status": "error",
                "message": "Authentication required.",
            },
            status=401,
        )
    return JsonResponse(
        {
            "status": "success",
            "user": UserSerializer(request.user).data,
        }
    )


@api_view(["GET", "PATCH"])
@permission_classes([IsAuthenticated])
def user_preferences(request):
    if request.method == "GET":
        preferences = UserPreference.objects.filter(user=request.user).first()
        if preferences is None:
            preferences = UserPreference(user=request.user)
        serializer = UserPreferenceSerializer(preferences)
        return success_response(data=serializer.data)
    serializer = UserPreferenceSerializer(data=request.data, partial=True)
    serializer.is_valid(raise_exception=True)
    preferences, _ = UserPreference.objects.update_or_create(user=request.user, defaults=serializer.validated_data)
    return success_response(
        data=UserPreferenceSerializer(preferences).data, message="Preferences updated successfully."
    )
