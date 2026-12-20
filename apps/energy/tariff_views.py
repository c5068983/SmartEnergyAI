from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from apps.common.responses import success_response

from apps.common.serializers import ForecastDateSerializer

from apps.energy.service_utils import call_household_service

from services import tariff_service


# ==================================================
# HOUSEHOLD ELECTRICITY TARIFF
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_tariff(request, household_id):
    """
    Return the 48 half-hourly electricity tariff
    intervals for the selected household and date.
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

        tariff_service.get_tariff_schedule,

        unavailable_message=(
            "Electricity tariff data is "
            "temporarily unavailable."
        ),

        **serializer.validated_data
    )

    return success_response(
        data=result
    )