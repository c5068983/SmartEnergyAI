import json
import logging

from pathlib import Path

from django.conf import settings

from rest_framework.exceptions import NotFound

from apps.common.exceptions import ServiceUnavailable


logger = logging.getLogger(__name__)


REPORT_DIR = (
    Path(settings.BASE_DIR)
    / "reports"
    / "comparison"
)


# ==================================================
# 1. APPROVED ANALYTICS REPORTS
# ==================================================

REPORTS = {

    "regression": {
        "filename": "overall_comparison.json",
        "title": "Regression Model Comparison"
    },

    "classification": {
        "filename": "classification_comparison.json",
        "title": "Classification Model Comparison"
    },

    "daily_consumption": {
        "filename": "daily_consumption_comparison.json",
        "title": "Daily Consumption Comparison"
    },

    "electricity_cost": {
        "filename": "electricity_cost_comparison.json",
        "title": "Electricity Cost Comparison"
    },

    "household_performance": {
        "filename": "household_performance.json",
        "title": "Household Model Performance"
    },

    "half_hour_performance": {
        "filename": "half_hour_performance.json",
        "title": "Half-Hour Forecasting Performance"
    },

    "daily_maximum": {
        "filename": "daily_maximum_comparison.json",
        "title": "Daily Maximum Consumption Comparison"
    },

    "peak_consumption": {
        "filename": "peak_consumption_comparison.json",
        "title": "Peak Consumption Comparison"
    },

    "prediction_bias": {
        "filename": "prediction_bias.json",
        "title": "Forecasting Prediction Bias"
    },

    "inference_benchmark": {
        "filename": "inference_benchmark.json",
        "title": "Model Inference Benchmark"
    }

}


# ==================================================
# 2. AVAILABLE REPORT CATALOGUE
# ==================================================

def get_available_reports():

    reports = []

    for report_id, definition in REPORTS.items():

        file_path = REPORT_DIR / definition["filename"]

        reports.append({

            "report_id": report_id,

            "title": definition["title"],

            "available": file_path.is_file()

        })

    return {

        "number_of_reports": len(reports),

        "number_of_available_reports": sum(
            report["available"]
            for report in reports
        ),

        "reports": reports
    }


# ==================================================
# 3. LOAD EVALUATION REPORT
# ==================================================

def load_report(report_id):

    if report_id not in REPORTS:

        raise NotFound(
            "Requested analytics report is unsupported."
        )

    definition = REPORTS[report_id]

    file_path = REPORT_DIR / definition["filename"]

    try:

        with file_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            result = json.load(file)

        if not isinstance(result, (dict, list)):

            raise ValueError(
                "Analytics report must contain an object or list."
            )

        # Ensure that the report contains valid JSON numbers.
        json.dumps(
            result,
            allow_nan=False
        )

    except (OSError, ValueError) as error:

        logger.warning(
            "Analytics report unavailable or invalid: %s",
            report_id
        )

        raise ServiceUnavailable(
            "Requested analytics report is "
            "temporarily unavailable."
        ) from error

    return {

        "report_id": report_id,

        "title": definition["title"],

        "report": result
    }


# ==================================================
# 4. ANALYTICS OVERVIEW
# ==================================================

def get_analytics_overview():

    overview = {}

    report_ids = [

        "regression",

        "classification",

        "electricity_cost",

        "inference_benchmark"
    ]

    for report_id in report_ids:

        overview[report_id] = load_report(
            report_id
        )["report"]

    return overview