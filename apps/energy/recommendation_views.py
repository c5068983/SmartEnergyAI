from collections.abc import Mapping

from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from rest_framework.exceptions import ValidationError

from apps.common.responses import success_response

from apps.energy.recommendation_serializers import (
    EnergyRecommendationSerializer
)

from apps.energy.service_utils import (
    call_household_service
)

from apps.energy.history_service import (
    record_energy_history
)

from services import recommendation_service


# ==================================================
# INTELLIGENT HOUSEHOLD ENERGY RECOMMENDATIONS
# ==================================================

@api_view(["POST"])
@permission_classes([IsAuthenticated])
def household_recommendations(
    request,
    household_id
):
    """
    Generate explainable energy recommendations using
    consumption forecasts, classification, tariff prices,
    appliance optimisation and Forward Chaining.
    """

    if not isinstance(request.data, Mapping):

        raise ValidationError(
            "Request body must be a JSON object."
        )

    data = request.data.copy()

    data["household_id"] = household_id

    serializer = EnergyRecommendationSerializer(
        data=data
    )

    serializer.is_valid(
        raise_exception=True
    )

    validated = dict(
        serializer.validated_data
    )

    # Extract the history-saving preference.
    save_history = validated.pop(
        "save_history"
    )

    # Convert API budget parameter to service parameter.
    validated["daily_budget_gbp"] = validated.pop(
        "daily_budget"
    )

    # Convert validated nested appliance parameters.
    if validated["appliance"] is not None:

        validated["appliance"] = dict(
            validated["appliance"]
        )

    # Generate energy recommendations.
    result = call_household_service(

        recommendation_service.generate_recommendations,

        unavailable_message=(
            "Required forecasting model, classification "
            "model or energy dataset is unavailable."
        ),

        **validated
    )

    # Save recommendations only when explicitly requested.
    if save_history:

        history = record_energy_history(

            user=request.user,

            kind="recommendation",

            parameters=validated,

            result=result
        )

        result = {

            **result,

            "history_id": history.pk
        }

    return success_response(
        data=result
    )