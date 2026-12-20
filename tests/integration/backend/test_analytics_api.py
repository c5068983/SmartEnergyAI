import json

import pytest

from rest_framework.test import APIClient

from apps.analytics import report_service


BASE_URL = "/api/analytics/"

REPORT_URL = BASE_URL + "reports/"

OVERVIEW_URL = BASE_URL + "overview/"


# ==================================================
# 1. AUTHENTICATION
# ==================================================

@pytest.mark.parametrize(
    "endpoint",
    [
        REPORT_URL,
        REPORT_URL + "regression/",
        REPORT_URL + "classification/",
        OVERVIEW_URL
    ]
)
def test_analytics_requires_authentication(
    endpoint
):

    response = APIClient().get(endpoint)

    assert response.status_code == 403


# ==================================================
# 2. REPORT CATALOGUE
# ==================================================

def test_analytics_report_catalogue(
    energy_client
):

    response = energy_client.get(REPORT_URL)

    assert response.status_code == 200

    result = response.json()["data"]

    assert result["number_of_reports"] == 10

    assert len(result["reports"]) == 10

    assert result[
        "number_of_available_reports"
    ] == 10

    for report in result["reports"]:

        assert report["available"] is True

        assert "filename" not in report

        assert "file_path" not in report


# ==================================================
# 3. REAL EVALUATION REPORTS
# ==================================================

@pytest.mark.parametrize(
    "report_id",
    list(report_service.REPORTS)
)
def test_real_analytics_report(
    energy_client,
    report_id
):

    response = energy_client.get(
        REPORT_URL + f"{report_id}/"
    )

    assert response.status_code == 200

    assert response.json()["status"] == "success"

    result = response.json()["data"]

    assert result["report_id"] == report_id

    assert result["title"]

    assert isinstance(
        result["report"],
        (dict, list)
    )

    filename = report_service.REPORTS[
        report_id
    ]["filename"]

    file_path = (
        report_service.REPORT_DIR / filename
    )

    with file_path.open(
        encoding="utf-8"
    ) as file:

        expected = json.load(file)

    assert result["report"] == expected


# ==================================================
# 4. MODEL COMPARISON OVERVIEW
# ==================================================

def test_analytics_overview(
    energy_client
):

    response = energy_client.get(
        OVERVIEW_URL
    )

    assert response.status_code == 200

    result = response.json()["data"]

    assert set(result) == {

        "regression",

        "classification",

        "electricity_cost",

        "inference_benchmark"
    }


# ==================================================
# 5. SECURITY
# ==================================================

def test_unknown_analytics_report(
    energy_client
):

    response = energy_client.get(
        REPORT_URL + "unknown/"
    )

    assert response.status_code == 404

    assert response.json()["status"] == "error"


def test_analytics_missing_report(
    energy_client,
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        report_service,
        "REPORT_DIR",
        tmp_path
    )

    response = energy_client.get(
        REPORT_URL + "regression/"
    )

    assert response.status_code == 503


def test_analytics_corrupted_report(
    energy_client,
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        report_service,
        "REPORT_DIR",
        tmp_path
    )

    (tmp_path / "overall_comparison.json").write_text(
        "invalid JSON",
        encoding="utf-8"
    )

    response = energy_client.get(
        REPORT_URL + "regression/"
    )

    assert response.status_code == 503


def test_unsupported_analytics_http_method(
    energy_client
):

    response = energy_client.post(
        REPORT_URL,
        {},
        format="json"
    )

    assert response.status_code == 405