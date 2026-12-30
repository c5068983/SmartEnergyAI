"""Energy API routes and OpenAPI documentation."""

from django.urls import path

from backend.api_documentation import (
    document_get, document_post, document_history_detail,
    ForecastBodySerializer, ApplianceBodySerializer, RecommendationBodySerializer,
    SPLIT_PARAMETER, DATE_PARAMETER, MODEL_PARAMETER, HISTORY_PARAMETERS,
)
from apps.energy import views

app_name = "energy"

HOUSEHOLD = "households/<str:household_id>/"
DATE_PARAMS = [SPLIT_PARAMETER, DATE_PARAMETER]
FORECAST_PARAMS = [*DATE_PARAMS, MODEL_PARAMETER]

# Route, view, documentation title, category, parameters and route name.
GET_ROUTES = [
    ("households/", views.household_list, "List available households",
     "Households", [SPLIT_PARAMETER], "household-list"),
    (HOUSEHOLD + "dates/", views.household_dates, "List available forecast dates",
     "Households", [SPLIT_PARAMETER], "household-dates"),
    (HOUSEHOLD + "history/", views.household_history, "Retrieve historical consumption",
     "Households", DATE_PARAMS, "household-history"),
    (HOUSEHOLD + "actual/", views.household_actual, "Retrieve actual consumption for evaluation",
     "Households", DATE_PARAMS, "household-actual"),
    (HOUSEHOLD + "forecast/", views.household_forecast, "Generate 24-hour consumption forecast",
     "Forecasting", FORECAST_PARAMS, "household-forecast"),
    (HOUSEHOLD + "tariff/", views.household_tariff, "Retrieve electricity tariff schedule",
     "Tariff and Cost", DATE_PARAMS, "household-tariff"),
    (HOUSEHOLD + "cost/", views.household_cost, "Estimate predicted electricity costs",
     "Tariff and Cost", FORECAST_PARAMS, "household-cost"),
    (HOUSEHOLD + "classification/", views.household_classification, "Classify consumption into LOW, MEDIUM and HIGH",
     "Classification", DATE_PARAMS, "household-classification"),
]

urlpatterns = [
    path(route, document_get(view, title, category, parameters), name=name)
    for route, view, title, category, parameters, name in GET_ROUTES
]

urlpatterns += [
    path(
        HOUSEHOLD + "appliance/optimise/",
        document_post(views.optimise_household_appliance, "Optimise appliance operating schedule",
                      "Appliances", ApplianceBodySerializer),
        name="appliance-optimise",
    ),
    path(
        HOUSEHOLD + "recommendations/",
        document_post(views.household_recommendations, "Generate explainable energy recommendations",
                      "Recommendations", RecommendationBodySerializer),
        name="household-recommendations",
    ),
    path(
        HOUSEHOLD + "forecast/save/",
        document_post(views.save_household_forecast, "Generate and save consumption forecast",
                      "History", ForecastBodySerializer, success_code=201),
        name="forecast-save",
    ),
    path(
        "history/",
        document_get(views.energy_history_list, "List saved energy results", "History", HISTORY_PARAMETERS),
        name="history-list",
    ),
    path("history/<int:history_id>/",
         document_history_detail(views.energy_history_detail), name="history-detail"),
]
