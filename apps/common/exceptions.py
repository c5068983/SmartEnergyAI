import logging

from rest_framework import status
from rest_framework.exceptions import (
    APIException,
    ValidationError
)
from rest_framework.views import exception_handler


logger = logging.getLogger(__name__)


class ServiceUnavailable(APIException):

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    default_detail = (
        "Required data or model is temporarily unavailable."
    )

    default_code = "service_unavailable"


def api_exception_handler(exc, context):
    """Provide consistent responses for recognised API errors."""

    response = exception_handler(exc, context)

    if response is None:

        logger.error(
            "Unhandled API exception",
            exc_info=(
                type(exc),
                exc,
                exc.__traceback__
            )
        )

        return None

    original_data = response.data

    if isinstance(exc, ValidationError):

        response.data = {
            "status": "error",
            "message": "Request validation failed.",
            "errors": original_data
        }

    elif (
        isinstance(original_data, dict)
        and "detail" in original_data
    ):

        response.data = {
            "status": "error",
            "message": str(original_data["detail"])
        }

    else:

        response.data = {
            "status": "error",
            "message": "Request failed.",
            "errors": original_data
        }

    return response