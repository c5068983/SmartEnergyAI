from django.shortcuts import render

# Create your views here.
from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from apps.common.responses import success_response

from apps.analytics import report_service


# ==================================================
# 1. REPORT CATALOGUE
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def analytics_report_list(request):

    return success_response(
        data=report_service.get_available_reports()
    )


# ==================================================
# 2. INDIVIDUAL REPORT
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def analytics_report_detail(request, report_id):

    result = report_service.load_report(
        report_id
    )

    return success_response(
        data=result
    )


# ==================================================
# 3. DASHBOARD OVERVIEW
# ==================================================

@api_view(["GET"])
@permission_classes([IsAuthenticated])
def analytics_overview(request):

    return success_response(
        data=report_service.get_analytics_overview()
    )