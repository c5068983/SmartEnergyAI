"""Authenticated access to AI evaluation reports."""

import json
import logging
from pathlib import Path

from django.conf import settings
from rest_framework.decorators import api_view, permission_classes
from rest_framework.exceptions import NotFound
from rest_framework.permissions import IsAuthenticated

from apps.common.exceptions import ServiceUnavailable
from apps.common.exceptions import success_response

logger = logging.getLogger(__name__)
REPORT_DIR = Path(settings.BASE_DIR) / "reports" / "comparison"

# Approved report catalogue prevents arbitrary file access.
REPORTS = {
    "regression": ("overall_comparison.json", "Regression Model Comparison"),
    "classification": ("classification_comparison.json", "Classification Model Comparison"),
    "daily_consumption": ("daily_consumption_comparison.json", "Daily Consumption Comparison"),
    "electricity_cost": ("electricity_cost_comparison.json", "Electricity Cost Comparison"),
    "household_performance": ("household_performance.json", "Household Model Performance"),
    "half_hour_performance": ("half_hour_performance.json", "Half-Hour Forecasting Performance"),
    "daily_maximum": ("daily_maximum_comparison.json", "Daily Maximum Consumption Comparison"),
    "peak_consumption": ("peak_consumption_comparison.json", "Peak Consumption Comparison"),
    "prediction_bias": ("prediction_bias.json", "Forecasting Prediction Bias"),
    "inference_benchmark": ("inference_benchmark.json", "Model Inference Benchmark"),
}

OVERVIEW_REPORTS = (
    "regression", "classification", "electricity_cost", "inference_benchmark"
)


def get_available_reports():
    """Return the report catalogue and file availability."""
    reports = [
        {
            "report_id": report_id,
            "title": title,
            "available": (REPORT_DIR / filename).is_file(),
        }
        for report_id, (filename, title) in REPORTS.items()
    ]
    return {
        "number_of_reports": len(reports),
        "number_of_available_reports": sum(r["available"] for r in reports),
        "reports": reports,
    }


def load_report(report_id):
    """Load and validate an approved JSON evaluation report."""
    if report_id not in REPORTS:
        raise NotFound("Requested analytics report is unsupported.")

    filename, title = REPORTS[report_id]

    try:
        with (REPORT_DIR / filename).open("r", encoding="utf-8") as file:
            result = json.load(file)

        if not isinstance(result, (dict, list)):
            raise ValueError("Analytics report must contain an object or list.")

        # Reject non-finite values before returning JSON to React.
        json.dumps(result, allow_nan=False)

    except (OSError, ValueError) as error:
        logger.warning("Analytics report unavailable or invalid: %s", report_id)
        raise ServiceUnavailable(
            "Requested analytics report is temporarily unavailable."
        ) from error

    return {"report_id": report_id, "title": title, "report": result}


def get_analytics_overview():
    """Collect the four primary AI performance reports."""
    return {
        report_id: load_report(report_id)["report"]
        for report_id in OVERVIEW_REPORTS
    }


# All analytics endpoints require an authenticated user.
@api_view(["GET"])
@permission_classes([IsAuthenticated])
def analytics_report_list(request):
    return success_response(data=get_available_reports())


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def analytics_report_detail(request, report_id):
    return success_response(data=load_report(report_id))


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def analytics_overview(request):
    return success_response(data=get_analytics_overview())
