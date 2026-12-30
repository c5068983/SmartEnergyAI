"""Consistent API responses and centralised exception handling."""

import logging

from rest_framework import status
from rest_framework.exceptions import APIException, ValidationError
from rest_framework.response import Response
from rest_framework.views import exception_handler

logger = logging.getLogger(__name__)


class ServiceUnavailable(APIException):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    default_detail = "Required data or model is temporarily unavailable."
    default_code = "service_unavailable"


def success_response(data=None, message=None, status_code=status.HTTP_200_OK):
    """Return a successful response using the shared API format."""
    payload = {"status": "success", "data": data}
    if message is not None:
        payload["message"] = message
    return Response(payload, status=status_code)


def error_response(message, errors=None, status_code=status.HTTP_400_BAD_REQUEST):
    """Return a structured error response."""
    payload = {"status": "error", "message": message}
    if errors is not None:
        payload["errors"] = errors
    return Response(payload, status=status_code)


def api_exception_handler(exc, context):
    """Normalise recognised API errors without exposing internal failures."""
    response = exception_handler(exc, context)

    if response is None:
        logger.error("Unhandled API exception", exc_info=(type(exc), exc, exc.__traceback__))
        return None

    original_data = response.data

    # Preserve validation errors for individual request fields.
    if isinstance(exc, ValidationError):
        response.data = {
            "status": "error",
            "message": "Request validation failed.",
            "errors": original_data,
        }
    elif isinstance(original_data, dict) and "detail" in original_data:
        response.data = {
            "status": "error",
            "message": str(original_data["detail"]),
        }
    else:
        response.data = {
            "status": "error",
            "message": "Request failed.",
            "errors": original_data,
        }

    return response
