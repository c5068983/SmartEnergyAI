from collections.abc import Mapping

from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from rest_framework.exceptions import (
    NotFound,
    ValidationError
)

from apps.common.responses import success_response

from apps.common.serializers import (
    ForecastRequestSerializer
)

from apps.energy.models import EnergyHistory

from apps.energy.history_serializers import (
    HistoryQuerySerializer,
    EnergyHistoryListSerializer,
    EnergyHistoryDetailSerializer
)

from apps.energy.history_service import (
    record_energy_history
)

from apps.energy.service_utils import (
    call_household_service
)

from services import household_service


# ==================================================
# 1. GENERATE AND SAVE A FORECAST
# ==================================================

@api_view(["POST"])
@permission_classes([IsAuthenticated])
def save_household_forecast(request, household_id):

    if not isinstance(request.data, Mapping):

        raise ValidationError(
            "Request body must be a JSON object."
        )

    data = request.data.copy()

    data["household_id"] = household_id

    serializer = ForecastRequestSerializer(
        data=data
    )

    serializer.is_valid(
        raise_exception=True
    )

    parameters = dict(
        serializer.validated_data
    )

    result = call_household_service(

        household_service.forecast_household,

        unavailable_message=(
            "Required forecasting model or "
            "dataset is temporarily unavailable."
        ),

        **parameters
    )

    history = record_energy_history(

        user=request.user,

        kind="forecast",

        parameters=parameters,

        result=result
    )

    return success_response(

        data={
            **result,
            "history_id": history.pk
        },

        status_code=201
    )


# ==================================================
# 2. RETRIEVE USER HISTORY
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def energy_history_list(request):

    serializer = HistoryQuerySerializer(
        data=request.query_params.dict()
    )

    serializer.is_valid(
        raise_exception=True
    )

    parameters = serializer.validated_data

    queryset = EnergyHistory.objects.filter(
        user=request.user
    )

    if "kind" in parameters:

        queryset = queryset.filter(
            kind=parameters["kind"]
        )

    limit = parameters["limit"]

    offset = parameters["offset"]

    total = queryset.count()

    entries = queryset[
        offset:offset + limit
    ]

    result = {

        "total": total,

        "limit": limit,

        "offset": offset,

        "history": EnergyHistoryListSerializer(
            entries,
            many=True
        ).data
    }

    return success_response(data=result)


# ==================================================
# 3. RETRIEVE OR DELETE A HISTORY ENTRY
# ==================================================

@api_view(["GET", "DELETE"])
@permission_classes([IsAuthenticated])
def energy_history_detail(request, history_id):

    history = EnergyHistory.objects.filter(

        pk=history_id,

        user=request.user

    ).first()

    if history is None:

        raise NotFound(
            "History entry is unavailable."
        )

    if request.method == "DELETE":

        history.delete()

        return success_response(
            message="History entry deleted."
        )

    serializer = EnergyHistoryDetailSerializer(
        history
    )

    return success_response(
        data=serializer.data
    )