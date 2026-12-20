import json

import pytest

from rest_framework.exceptions import NotFound

from apps.analytics import report_service

from apps.common.exceptions import ServiceUnavailable


# ==================================================
# 1. APPROVED REPORT CONFIGURATION
# ==================================================

def test_number_of_approved_reports():

    assert len(report_service.REPORTS) == 10


def test_unique_report_filenames():

    filenames = [

        definition["filename"]

        for definition in report_service.REPORTS.values()
    ]

    assert len(filenames) == len(set(filenames))


# ==================================================
# 2. REPORT LOADING
# ==================================================

@pytest.mark.parametrize(
    "content",
    [
        {"accuracy": 0.7},
        [{"model": "CNN", "mae": 0.1}]
    ]
)
def test_valid_report(
    tmp_path,
    monkeypatch,
    content
):

    monkeypatch.setattr(
        report_service,
        "REPORT_DIR",
        tmp_path
    )

    file_path = tmp_path / "overall_comparison.json"

    file_path.write_text(
        json.dumps(content),
        encoding="utf-8"
    )

    result = report_service.load_report(
        "regression"
    )

    assert result["report_id"] == "regression"

    assert result["report"] == content


def test_report_catalogue(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        report_service,
        "REPORT_DIR",
        tmp_path
    )

    file_path = tmp_path / "overall_comparison.json"

    file_path.write_text(
        "{}",
        encoding="utf-8"
    )

    result = report_service.get_available_reports()

    assert result["number_of_reports"] == 10

    assert result[
        "number_of_available_reports"
    ] == 1

    regression = next(

        item

        for item in result["reports"]

        if item["report_id"] == "regression"
    )

    assert regression["available"] is True


# ==================================================
# 3. SECURITY AND ERROR HANDLING
# ==================================================

@pytest.mark.parametrize(
    "report_id",
    [
        "unknown",
        "../settings",
        "../../.env",
        "reports.json"
    ]
)
def test_unsupported_report(report_id):

    with pytest.raises(NotFound):

        report_service.load_report(report_id)


def test_missing_report(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        report_service,
        "REPORT_DIR",
        tmp_path
    )

    with pytest.raises(ServiceUnavailable):

        report_service.load_report("regression")


@pytest.mark.parametrize(
    "content",
    [
        "invalid json",
        '{"accuracy": NaN}',
        '{"accuracy": Infinity}',
        '{"accuracy": -Infinity}',
        '{"accuracy": 1e999}',
        '"unexpected string"',
        "123",
        "null"
    ]
)
def test_invalid_report_content(
    tmp_path,
    monkeypatch,
    content
):

    monkeypatch.setattr(
        report_service,
        "REPORT_DIR",
        tmp_path
    )

    file_path = tmp_path / "overall_comparison.json"

    file_path.write_text(
        content,
        encoding="utf-8"
    )

    with pytest.raises(ServiceUnavailable):

        report_service.load_report("regression")


# ==================================================
# 4. DASHBOARD OVERVIEW
# ==================================================

def test_analytics_overview(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        report_service,
        "REPORT_DIR",
        tmp_path
    )

    report_ids = [
        "regression",
        "classification",
        "electricity_cost",
        "inference_benchmark"
    ]

    for report_id in report_ids:

        filename = report_service.REPORTS[
            report_id
        ]["filename"]

        (tmp_path / filename).write_text(

            json.dumps({
                "report": report_id
            }),

            encoding="utf-8"
        )

    result = report_service.get_analytics_overview()

    assert set(result) == set(report_ids)

    for report_id in report_ids:

        assert result[report_id] == {
            "report": report_id
        }