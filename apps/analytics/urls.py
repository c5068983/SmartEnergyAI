from django.urls import path

from backend.api_documentation import (
    document_get
)

from apps.analytics.report_views import (
    analytics_report_list,
    analytics_report_detail,
    analytics_overview
)


app_name = "analytics"


urlpatterns = [

    path(
        "reports/",
        document_get(
            analytics_report_list,
            "List available evaluation reports",
            "Analytics"
        ),
        name="report-list"
    ),

    path(
        "reports/<str:report_id>/",
        document_get(
            analytics_report_detail,
            "Retrieve an evaluation report",
            "Analytics"
        ),
        name="report-detail"
    ),

    path(
        "overview/",
        document_get(
            analytics_overview,
            "Retrieve AI performance overview",
            "Analytics"
        ),
        name="analytics-overview"
    ),

]