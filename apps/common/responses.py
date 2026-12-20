from rest_framework import status
from rest_framework.response import Response


def success_response(
    data=None,
    message=None,
    status_code=status.HTTP_200_OK
):
    """Create a consistent successful API response."""

    payload = {
        "status": "success",
        "data": data
    }

    if message is not None:
        payload["message"] = message

    return Response(payload, status=status_code)


def error_response(
    message,
    errors=None,
    status_code=status.HTTP_400_BAD_REQUEST
):
    """Create a consistent error API response."""

    payload = {
        "status": "error",
        "message": message
    }

    if errors is not None:
        payload["errors"] = errors

    return Response(payload, status=status_code)