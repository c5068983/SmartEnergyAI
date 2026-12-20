from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from apps.common.responses import success_response

from apps.common.serializers import ForecastRequestSerializer

from apps.energy.service_utils import call_household_service

from services import cost_service


# ==================================================
# HOUSEHOLD ELECTRICITY COST ESTIMATION
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_cost(request, household_id):
    """
    Estimate electricity consumption costs using
    predicted consumption and historical tariff prices.
    """

    data = request.query_params.dict()

    data["household_id"] = household_id

    serializer = ForecastRequestSerializer(
        data=data
    )

    serializer.is_valid(
        raise_exception=True
    )

    result = call_household_service(

        cost_service.estimate_household_cost,

        unavailable_message=(
            "Required forecasting model or tariff "
            "dataset is temporarily unavailable."
        ),

        **serializer.validated_data
    )

    return success_response(
        data=result
    )