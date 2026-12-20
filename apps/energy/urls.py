from django.urls import path

from backend.api_documentation import (
    document_get,
    document_post,
    document_history_detail,
    ForecastBodySerializer,
    ApplianceBodySerializer,
    RecommendationBodySerializer,
    SPLIT_PARAMETER,
    DATE_PARAMETER,
    MODEL_PARAMETER,
    HISTORY_PARAMETERS
)

from apps.energy.household_views import (
    household_list,
    household_dates,
    household_history,
    household_actual
)

from apps.energy.forecast_views import (
    household_forecast
)

from apps.energy.tariff_views import (
    household_tariff
)

from apps.energy.cost_views import (
    household_cost
)

from apps.energy.classification_views import (
    household_classification
)

from apps.energy.appliance_views import (
    optimise_household_appliance
)

from apps.energy.recommendation_views import (
    household_recommendations
)

from apps.energy.history_views import (
    save_household_forecast,
    energy_history_list,
    energy_history_detail
)


app_name = "energy"

DATE_PARAMS = [
    SPLIT_PARAMETER,
    DATE_PARAMETER
]

FORECAST_PARAMS = [
    SPLIT_PARAMETER,
    DATE_PARAMETER,
    MODEL_PARAMETER
]


urlpatterns = [

    path(
        "households/",
        document_get(
            household_list,
            "List available households",
            "Households",
            [SPLIT_PARAMETER]
        ),
        name="household-list"
    ),

    path(
        "households/<str:household_id>/dates/",
        document_get(
            household_dates,
            "List available forecast dates",
            "Households",
            [SPLIT_PARAMETER]
        ),
        name="household-dates"
    ),

    path(
        "households/<str:household_id>/history/",
        document_get(
            household_history,
            "Retrieve historical consumption",
            "Households",
            DATE_PARAMS
        ),
        name="household-history"
    ),

    path(
        "households/<str:household_id>/actual/",
        document_get(
            household_actual,
            "Retrieve actual consumption for evaluation",
            "Households",
            DATE_PARAMS
        ),
        name="household-actual"
    ),

    path(
        "households/<str:household_id>/forecast/",
        document_get(
            household_forecast,
            "Generate 24-hour consumption forecast",
            "Forecasting",
            FORECAST_PARAMS
        ),
        name="household-forecast"
    ),

    path(
        "households/<str:household_id>/tariff/",
        document_get(
            household_tariff,
            "Retrieve electricity tariff schedule",
            "Tariff and Cost",
            DATE_PARAMS
        ),
        name="household-tariff"
    ),

    path(
        "households/<str:household_id>/cost/",
        document_get(
            household_cost,
            "Estimate predicted electricity costs",
            "Tariff and Cost",
            FORECAST_PARAMS
        ),
        name="household-cost"
    ),

    path(
        "households/<str:household_id>/classification/",
        document_get(
            household_classification,
            "Classify consumption into LOW, MEDIUM and HIGH",
            "Classification",
            DATE_PARAMS
        ),
        name="household-classification"
    ),

    path(
        "households/<str:household_id>/appliance/optimise/",
        document_post(
            optimise_household_appliance,
            "Optimise appliance operating schedule",
            "Appliances",
            ApplianceBodySerializer
        ),
        name="appliance-optimise"
    ),

    path(
        "households/<str:household_id>/recommendations/",
        document_post(
            household_recommendations,
            "Generate explainable energy recommendations",
            "Recommendations",
            RecommendationBodySerializer
        ),
        name="household-recommendations"
    ),

    path(
        "households/<str:household_id>/forecast/save/",
        document_post(
            save_household_forecast,
            "Generate and save consumption forecast",
            "History",
            ForecastBodySerializer,
            success_code=201
        ),
        name="forecast-save"
    ),

    path(
        "history/",
        document_get(
            energy_history_list,
            "List saved energy results",
            "History",
            HISTORY_PARAMETERS
        ),
        name="history-list"
    ),

    path(
        "history/<int:history_id>/",
        document_history_detail(
            energy_history_detail
        ),
        name="history-detail"
    ),

]