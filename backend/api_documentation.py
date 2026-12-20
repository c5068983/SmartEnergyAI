from rest_framework import serializers

from drf_spectacular.utils import (
    OpenApiParameter,
    extend_schema,
    extend_schema_view
)

from apps.common.serializers import (
    ForecastRequestSerializer
)

from apps.energy.appliance_serializers import (
    ApplianceRequestSerializer
)

from apps.energy.recommendation_serializers import (
    EnergyRecommendationSerializer
)

from apps.accounts.preferences_serializers import (
    UserPreferenceSerializer
)


# ==================================================
# 1. COMMON RESPONSE SCHEMAS
# ==================================================

class SuccessResponseSerializer(
    serializers.Serializer
):

    status = serializers.CharField()

    data = serializers.JSONField(
        allow_null=True,
        required=False
    )

    message = serializers.CharField(
        required=False
    )


class ErrorResponseSerializer(
    serializers.Serializer
):

    status = serializers.CharField()

    message = serializers.CharField()

    errors = serializers.JSONField(
        required=False
    )


# ==================================================
# 2. REQUEST BODY DOCUMENTATION
# The household identifier is supplied in the URL.
# ==================================================

class ForecastBodySerializer(
    ForecastRequestSerializer
):

    household_id = None


class ApplianceBodySerializer(
    ApplianceRequestSerializer
):

    household_id = None


class RecommendationBodySerializer(
    EnergyRecommendationSerializer
):

    household_id = None


# ==================================================
# 3. COMMON QUERY PARAMETERS
# ==================================================

SPLIT_PARAMETER = OpenApiParameter(

    name="split",

    type=str,

    location=OpenApiParameter.QUERY,

    enum=["train", "validation", "test"],

    default="test",

    description="Historical dataset split."
)


DATE_PARAMETER = OpenApiParameter(

    name="forecast_date",

    type=str,

    location=OpenApiParameter.QUERY,

    required=True,

    description="Forecast date in YYYY-MM-DD format."
)


MODEL_PARAMETER = OpenApiParameter(

    name="model",

    type=str,

    location=OpenApiParameter.QUERY,

    enum=[
        "baseline",
        "random_forest",
        "cnn",
        "both"
    ],

    default="cnn",

    description="Selected forecasting model."
)


CSRF_PARAMETER = OpenApiParameter(

    name="X-CSRFToken",

    type=str,

    location=OpenApiParameter.HEADER,

    required=True,

    description="CSRF token associated with the session."
)


HISTORY_PARAMETERS = [

    OpenApiParameter(

        name="kind",

        type=str,

        enum=["forecast", "recommendation"]
    ),

    OpenApiParameter(

        name="limit",

        type=int,

        default=20,

        description="Number of results, maximum 100."
    ),

    OpenApiParameter(

        name="offset",

        type=int,

        default=0
    )
]


# ==================================================
# 4. DOCUMENTATION HELPERS
# ==================================================

def response_schemas(success_code=200):

    return {

        success_code: SuccessResponseSerializer,

        400: ErrorResponseSerializer,

        403: ErrorResponseSerializer,

        404: ErrorResponseSerializer,

        503: ErrorResponseSerializer
    }


def document_get(
    view,
    summary,
    tag,
    parameters=None
):

    return extend_schema(

        summary=summary,

        tags=[tag],

        request=None,

        parameters=parameters or [],

        responses=response_schemas()

    )(view)


def document_post(
    view,
    summary,
    tag,
    request_serializer,
    success_code=200
):

    return extend_schema(

        summary=summary,

        tags=[tag],

        request=request_serializer,

        parameters=[CSRF_PARAMETER],

        responses=response_schemas(success_code)

    )(view)


def document_preferences(view):

    return extend_schema_view(

        get=extend_schema(

            summary="Retrieve user preferences",

            tags=["User Preferences"],

            responses=response_schemas()
        ),

        patch=extend_schema(

            summary="Update user preferences",

            tags=["User Preferences"],

            request=UserPreferenceSerializer,

            parameters=[CSRF_PARAMETER],

            responses=response_schemas()
        )

    )(view)


def document_history_detail(view):

    return extend_schema_view(

        get=extend_schema(

            summary="Retrieve a saved energy result",

            tags=["History"],

            responses=response_schemas()
        ),

        delete=extend_schema(

            summary="Delete a saved energy result",

            tags=["History"],

            parameters=[CSRF_PARAMETER],

            responses=response_schemas()
        )

    )(view)


# ==================================================
# 5. PLAIN DJANGO AUTHENTICATION AND HEALTH ENDPOINTS
# ==================================================

def add_django_endpoints(
    result,
    generator,
    request,
    public
):

    paths = result.setdefault(
        "paths",
        {}
    )

    def add_endpoint(
        path,
        method,
        summary,
        tag,
        authenticated=False,
        body=None,
        success_code="200"
    ):

        success = {

            "description": "Successful response",

            "content": {

                "application/json": {

                    "schema": {

                        "type": "object",

                        "additionalProperties": True
                    }
                }
            }
        }

        operation = {

            "operationId": (
                method + "_"
                + path.strip("/").replace("/", "_")
            ),

            "summary": summary,

            "tags": [tag],

            "security": (
                [{"cookieAuth": []}]
                if authenticated
                else []
            ),

            "responses": {

                success_code: success,

                "400": {
                    "description": "Invalid request"
                },

                "401": {
                    "description": "Authentication required or failed"
                },

                "403": {
                    "description": "Permission or CSRF failure"
                }
            }
        }

        if method in ("post", "patch", "delete"):

            operation["parameters"] = [{

                "name": "X-CSRFToken",

                "in": "header",

                "required": True,

                "schema": {"type": "string"}
            }]

        if body is not None:

            operation["requestBody"] = {

                "required": True,

                "content": {

                    "application/json": {

                        "schema": body
                    }
                }
            }

        paths.setdefault(path, {}).setdefault(
            method,
            operation
        )

    add_endpoint(

        "/api/health/",

        "get",

        "Check API health",

        "System"
    )

    add_endpoint(

        "/api/auth/csrf/",

        "get",

        "Retrieve CSRF token",

        "Authentication"
    )

    add_endpoint(

        "/api/auth/register/",

        "post",

        "Register a user",

        "Authentication",

        success_code="201",

        body={

            "type": "object",

            "required": [
                "username",
                "email",
                "password"
            ],

            "properties": {

                "username": {
                    "type": "string"
                },

                "email": {
                    "type": "string",
                    "format": "email"
                },

                "password": {
                    "type": "string",
                    "format": "password"
                }
            }
        }
    )

    add_endpoint(

        "/api/auth/login/",

        "post",

        "Sign in",

        "Authentication",

        body={

            "type": "object",

            "required": [
                "username",
                "password"
            ],

            "properties": {

                "username": {
                    "type": "string"
                },

                "password": {
                    "type": "string",
                    "format": "password"
                }
            }
        }
    )

    add_endpoint(

        "/api/auth/logout/",

        "post",

        "Sign out",

        "Authentication",

        authenticated=True
    )

    add_endpoint(

        "/api/auth/me/",

        "get",

        "Retrieve current user",

        "Authentication",

        authenticated=True
    )

    return result