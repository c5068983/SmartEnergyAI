from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from apps.common.responses import success_response

from apps.common.serializers import ForecastDateSerializer

from apps.energy.service_utils import call_household_service

from services import classification_service


# ==================================================
# HOUSEHOLD CONSUMPTION CLASSIFICATION
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_classification(request, household_id):
    """
    Classify the next 48 half-hour electricity
    consumption intervals into LOW, MEDIUM and HIGH.
    """

    data = request.query_params.dict()

    data["household_id"] = household_id

    serializer = ForecastDateSerializer(
        data=data
    )

    serializer.is_valid(
        raise_exception=True
    )

    result = call_household_service(

        classification_service.classify_household,

        unavailable_message=(
            "Required classification model or "
            "dataset is temporarily unavailable."
        ),

        **serializer.validated_data
    )

    return success_response(
        data=result
    )