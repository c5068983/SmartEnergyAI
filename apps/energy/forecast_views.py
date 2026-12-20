from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from apps.common.responses import success_response

from apps.common.serializers import ForecastRequestSerializer

from apps.energy.service_utils import call_household_service

from services import household_service


# ==================================================
# HOUSEHOLD CONSUMPTION FORECAST
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_forecast(request, household_id):
    """
    Generate a 24-hour electricity consumption forecast
    using the selected forecasting model.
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

        household_service.forecast_household,

        unavailable_message=(
            "Required forecasting dataset or model "
            "is temporarily unavailable."
        ),

        **serializer.validated_data
    )

    return success_response(
        data=result
    )