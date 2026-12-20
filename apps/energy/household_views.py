from rest_framework.decorators import (
    api_view,
    permission_classes
)
from rest_framework.permissions import IsAuthenticated

from apps.common.responses import success_response

from apps.energy.service_utils import call_household_service
from apps.common.serializers import (
    DatasetQuerySerializer,
    HouseholdQuerySerializer,
    ForecastDateSerializer
)

from services import household_service


# ==================================================
# 2. AVAILABLE HOUSEHOLDS
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_list(request):

    serializer = DatasetQuerySerializer(
        data=request.query_params.dict()
    )

    serializer.is_valid(raise_exception=True)

    result = call_household_service(
        household_service.get_households,
        **serializer.validated_data
    )

    return success_response(data=result)


# ==================================================
# 3. AVAILABLE FORECAST DATES
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_dates(request, household_id):

    data = request.query_params.dict()

    data["household_id"] = household_id

    serializer = HouseholdQuerySerializer(data=data)

    serializer.is_valid(raise_exception=True)

    result = call_household_service(
        household_service.get_available_dates,
        **serializer.validated_data
    )

    return success_response(data=result)


# ==================================================
# 4. HISTORICAL CONSUMPTION
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_history(request, household_id):

    data = request.query_params.dict()

    data["household_id"] = household_id

    serializer = ForecastDateSerializer(data=data)

    serializer.is_valid(raise_exception=True)

    result = call_household_service(
        household_service.get_household_history,
        **serializer.validated_data
    )

    return success_response(data=result)


# ==================================================
# 5. ACTUAL CONSUMPTION
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_actual(request, household_id):
    """Return actual consumption for retrospective evaluation."""

    data = request.query_params.dict()

    data["household_id"] = household_id

    serializer = ForecastDateSerializer(data=data)

    serializer.is_valid(raise_exception=True)

    result = call_household_service(
        household_service.get_actual_consumption,
        **serializer.validated_data
    )

    result = {
        **result,
        "split": serializer.validated_data["split"]
    }

    return success_response(data=result)