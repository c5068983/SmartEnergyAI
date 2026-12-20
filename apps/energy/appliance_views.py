from collections.abc import Mapping

from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from rest_framework.exceptions import ValidationError

from apps.common.responses import success_response

from apps.energy.appliance_serializers import (
    ApplianceRequestSerializer
)

from apps.energy.service_utils import (
    call_household_service
)

from services import appliance_service


# ==================================================
# APPLIANCE SCHEDULE OPTIMISATION
# ==================================================

@api_view(["POST"])
@permission_classes([IsAuthenticated])
def optimise_household_appliance(
    request,
    household_id
):
    """
    Evaluate feasible appliance operating schedules
    and identify a cheaper electricity tariff period.
    """

    if not isinstance(request.data, Mapping):

        raise ValidationError(
            "Request body must be a JSON object."
        )

    data = request.data.copy()

    data["household_id"] = household_id

    serializer = ApplianceRequestSerializer(
        data=data
    )

    serializer.is_valid(
        raise_exception=True
    )

    validated = dict(
        serializer.validated_data
    )

    appliance = validated.pop("appliance")

    result = call_household_service(

        appliance_service.optimise_appliance_schedule,

        unavailable_message=(
            "Electricity tariff data required for "
            "appliance optimisation is unavailable."
        ),

        **validated,

        **appliance
    )

    return success_response(
        data=result
    )