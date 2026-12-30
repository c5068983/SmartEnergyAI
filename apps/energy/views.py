"""Authenticated energy forecasting, recommendations and history APIs."""

from collections.abc import Mapping

from rest_framework.decorators import api_view, permission_classes
from rest_framework.exceptions import NotFound, ValidationError
from rest_framework.permissions import IsAuthenticated

from apps.common.exceptions import ServiceUnavailable
from apps.common.exceptions import success_response
from apps.common.serializers import (
    DatasetQuerySerializer,
    HouseholdQuerySerializer,
    ForecastDateSerializer,
    ForecastRequestSerializer,
)
from apps.energy.models import EnergyHistory
from apps.energy.serializers import (
    ApplianceRequestSerializer,
    EnergyRecommendationSerializer,
    HistoryQuerySerializer,
    EnergyHistoryListSerializer,
    EnergyHistoryDetailSerializer,
)
from services import (
    household_service,
    cost_service,
    classification_service,
    recommendation_service,
)


def validate_request(serializer_class, data):
    """Validate API parameters using the existing serializers."""
    serializer = serializer_class(data=data)
    serializer.is_valid(raise_exception=True)
    return dict(serializer.validated_data)


def household_parameters(request, serializer_class, household_id, body=False):
    """Combine request parameters with the household identifier."""
    if body:
        if not isinstance(request.data, Mapping):
            raise ValidationError("Request body must be a JSON object.")
        data = request.data.copy()
    else:
        data = request.query_params.dict()

    data["household_id"] = household_id
    return validate_request(serializer_class, data)


def call_household_service(
    function, *, unavailable_message="Household dataset is temporarily unavailable.", **kwargs
):
    """Translate service failures into appropriate HTTP errors."""
    try:
        return function(**kwargs)
    except FileNotFoundError as error:
        raise ServiceUnavailable(unavailable_message) from error
    except ValueError as error:
        message = str(error)

        if message.startswith("No valid forecasting window for ") or (
            message.startswith("Household ") and "is not available" in message
        ):
            raise NotFound("Household or forecast date is unavailable.") from error

        if message.startswith("Expected 48 tariff intervals"):
            if "but found 0 " in message:
                raise NotFound(
                    "No tariff schedule is available for the selected household and date."
                ) from error
            raise ServiceUnavailable(
                "A complete tariff schedule is temporarily unavailable."
            ) from error
        raise


def household_response(request, household_id, serializer_class, function, **options):
    """Shared execution pipeline for household GET endpoints."""
    parameters = household_parameters(request, serializer_class, household_id)
    result = call_household_service(function, **options, **parameters)
    return success_response(data=result)


def record_energy_history(user, kind, parameters, result):
    """Persist a server-generated result for its authenticated owner."""
    return EnergyHistory.objects.create(
        user=user,
        kind=kind,
        household_id=parameters["household_id"],
        forecast_date=parameters["forecast_date"],
        dataset_split=parameters["split"],
        model=parameters["model"],
        parameters=dict(parameters),
        result=result,
    )


# Household data and historical consumption.
@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_list(request):
    parameters = validate_request(DatasetQuerySerializer, request.query_params.dict())
    return success_response(
        data=call_household_service(household_service.get_households, **parameters)
    )


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_dates(request, household_id):
    return household_response(
        request, household_id, HouseholdQuerySerializer,
        household_service.get_available_dates,
    )


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_history(request, household_id):
    return household_response(
        request, household_id, ForecastDateSerializer,
        household_service.get_household_history,
    )


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_actual(request, household_id):
    """Actual consumption is used only for retrospective evaluation."""
    parameters = household_parameters(request, ForecastDateSerializer, household_id)
    result = call_household_service(household_service.get_actual_consumption, **parameters)
    return success_response(data={**result, "split": parameters["split"]})


# Forecasting, tariff estimation and consumption classification.
@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_forecast(request, household_id):
    return household_response(
        request, household_id, ForecastRequestSerializer,
        household_service.forecast_household,
        unavailable_message="Required forecasting dataset or model is temporarily unavailable.",
    )


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_tariff(request, household_id):
    return household_response(
        request, household_id, ForecastDateSerializer,
        cost_service.get_tariff_schedule,
        unavailable_message="Electricity tariff data is temporarily unavailable.",
    )


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_cost(request, household_id):
    return household_response(
        request, household_id, ForecastRequestSerializer,
        cost_service.estimate_household_cost,
        unavailable_message="Required forecasting model or tariff dataset is temporarily unavailable.",
    )


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def household_classification(request, household_id):
    return household_response(
        request, household_id, ForecastDateSerializer,
        classification_service.classify_household,
        unavailable_message="Required classification model or dataset is temporarily unavailable.",
    )


# Appliance optimisation and explainable recommendations.
@api_view(["POST"])
@permission_classes([IsAuthenticated])
def optimise_household_appliance(request, household_id):
    parameters = household_parameters(request, ApplianceRequestSerializer, household_id, body=True)
    appliance = parameters.pop("appliance")
    result = call_household_service(
        recommendation_service.optimise_appliance_schedule,
        unavailable_message="Electricity tariff data required for appliance optimisation is unavailable.",
        **parameters, **appliance,
    )
    return success_response(data=result)


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def household_recommendations(request, household_id):
    parameters = household_parameters(request, EnergyRecommendationSerializer, household_id, body=True)

    # Translate API parameters into the recommendation service format.
    save_history = parameters.pop("save_history")
    parameters["daily_budget_gbp"] = parameters.pop("daily_budget")

    if parameters["appliance"] is not None:
        parameters["appliance"] = dict(parameters["appliance"])

    result = call_household_service(
        recommendation_service.generate_recommendations,
        unavailable_message="Required forecasting model, classification model or energy dataset is unavailable.",
        **parameters,
    )

    # Persist recommendations only when explicitly requested.
    if save_history:
        history = record_energy_history(request.user, "recommendation", parameters, result)
        result = {**result, "history_id": history.pk}

    return success_response(data=result)


# User-specific forecast and recommendation history.
@api_view(["POST"])
@permission_classes([IsAuthenticated])
def save_household_forecast(request, household_id):
    parameters = household_parameters(request, ForecastRequestSerializer, household_id, body=True)
    result = call_household_service(
        household_service.forecast_household,
        unavailable_message="Required forecasting model or dataset is temporarily unavailable.",
        **parameters,
    )
    history = record_energy_history(request.user, "forecast", parameters, result)
    return success_response(data={**result, "history_id": history.pk}, status_code=201)


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def energy_history_list(request):
    parameters = validate_request(HistoryQuerySerializer, request.query_params.dict())

    # Users can access only their own saved results.
    queryset = EnergyHistory.objects.filter(user=request.user)
    if "kind" in parameters:
        queryset = queryset.filter(kind=parameters["kind"])

    limit, offset = parameters["limit"], parameters["offset"]
    return success_response(data={
        "total": queryset.count(),
        "limit": limit,
        "offset": offset,
        "history": EnergyHistoryListSerializer(
            queryset[offset:offset + limit], many=True
        ).data,
    })


@api_view(["GET", "DELETE"])
@permission_classes([IsAuthenticated])
def energy_history_detail(request, history_id):
    history = EnergyHistory.objects.filter(pk=history_id, user=request.user).first()

    if history is None:
        raise NotFound("History entry is unavailable.")

    if request.method == "DELETE":
        history.delete()
        return success_response(message="History entry deleted.")

    return success_response(data=EnergyHistoryDetailSerializer(history).data)
