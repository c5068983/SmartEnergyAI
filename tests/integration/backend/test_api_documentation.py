import json

import pytest

from rest_framework.test import APIClient


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/schema/",
        "/api/docs/",
        "/api/redoc/"
    ]
)
def test_documentation_requires_authentication(
    endpoint
):

    response = APIClient().get(endpoint)

    assert response.status_code == 403


@pytest.fixture
def api_schema(energy_client):

    response = energy_client.get(
        "/api/schema/",
        {"format": "json"}
    )

    assert response.status_code == 200

    return json.loads(response.content)


def test_openapi_schema(api_schema):

    assert api_schema["openapi"].startswith("3.")

    assert api_schema["info"][
        "title"
    ] == "SmartEnergyAI API"

    assert api_schema["paths"]


@pytest.mark.parametrize(
    "path, method",
    [
        ("/api/health/", "get"),
        ("/api/auth/csrf/", "get"),
        ("/api/auth/register/", "post"),
        ("/api/auth/login/", "post"),
        ("/api/auth/logout/", "post"),
        ("/api/auth/me/", "get"),
        ("/api/auth/preferences/", "get"),
        ("/api/auth/preferences/", "patch"),

        (
            "/api/energy/households/",
            "get"
        ),

        (
            "/api/energy/households/{household_id}/dates/",
            "get"
        ),

        (
            "/api/energy/households/{household_id}/history/",
            "get"
        ),

        (
            "/api/energy/households/{household_id}/actual/",
            "get"
        ),

        (
            "/api/energy/households/{household_id}/forecast/",
            "get"
        ),

        (
            "/api/energy/households/{household_id}/tariff/",
            "get"
        ),

        (
            "/api/energy/households/{household_id}/cost/",
            "get"
        ),

        (
            "/api/energy/households/{household_id}/classification/",
            "get"
        ),

        (
            "/api/energy/households/{household_id}/appliance/optimise/",
            "post"
        ),

        (
            "/api/energy/households/{household_id}/recommendations/",
            "post"
        ),

        (
            "/api/energy/households/{household_id}/forecast/save/",
            "post"
        ),

        (
            "/api/energy/history/",
            "get"
        ),

        (
            "/api/energy/history/{history_id}/",
            "get"
        ),

        (
            "/api/energy/history/{history_id}/",
            "delete"
        ),

        (
            "/api/analytics/reports/",
            "get"
        ),

        (
            "/api/analytics/reports/{report_id}/",
            "get"
        ),

        (
            "/api/analytics/overview/",
            "get"
        )
    ]
)
def test_api_endpoint_documented(
    api_schema,
    path,
    method
):

    assert path in api_schema["paths"]

    assert method in api_schema["paths"][path]


def test_swagger_ui_available(energy_client):

    response = energy_client.get(
        "/api/docs/"
    )

    assert response.status_code == 200


def test_redoc_available(energy_client):

    response = energy_client.get(
        "/api/redoc/"
    )

    assert response.status_code == 200