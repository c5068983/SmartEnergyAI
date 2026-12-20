import pytest

from apps.energy.appliance_serializers import (
    ApplianceParametersSerializer,
    ApplianceRequestSerializer
)


VALID_APPLIANCE = {

    "appliance_name": "Washing Machine",

    "energy_kwh": 1.0,

    "duration_intervals": 2,

    "original_start": 10,

    "earliest_start": 0,

    "latest_finish": 48
}


# ==================================================
# 1. VALID APPLIANCE
# ==================================================

def test_valid_appliance_parameters():

    serializer = ApplianceParametersSerializer(
        data=VALID_APPLIANCE
    )

    assert serializer.is_valid()


def test_default_operating_hours():

    data = {
        key: value
        for key, value in VALID_APPLIANCE.items()
        if key not in (
            "earliest_start",
            "latest_finish"
        )
    }

    serializer = ApplianceParametersSerializer(
        data=data
    )

    assert serializer.is_valid()

    assert serializer.validated_data[
        "earliest_start"
    ] == 0

    assert serializer.validated_data[
        "latest_finish"
    ] == 48


# ==================================================
# 2. ENERGY VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "energy",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "invalid"
    ]
)
def test_invalid_appliance_energy(energy):

    serializer = ApplianceParametersSerializer(
        data={
            **VALID_APPLIANCE,
            "energy_kwh": energy
        }
    )

    assert not serializer.is_valid()


# ==================================================
# 3. NAME VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "name",
    ["", "   ", "A" * 101]
)
def test_invalid_appliance_name(name):

    serializer = ApplianceParametersSerializer(
        data={
            **VALID_APPLIANCE,
            "appliance_name": name
        }
    )

    assert not serializer.is_valid()


# ==================================================
# 4. SCHEDULING VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "overrides",
    [
        {"duration_intervals": 0},
        {"duration_intervals": 49},
        {"original_start": -1},
        {"original_start": 48},
        {"earliest_start": -1},
        {"earliest_start": 48},
        {"latest_finish": 0},
        {"latest_finish": 49},
        {"original_start": 47},
        {"earliest_start": 11},
        {"latest_finish": 11},
        {"earliest_start": 20, "latest_finish": 10},
        {"earliest_start": 10, "latest_finish": 11},
        {"duration_intervals": 1.5}
    ]
)
def test_invalid_scheduling_parameters(overrides):

    serializer = ApplianceParametersSerializer(
        data={
            **VALID_APPLIANCE,
            **overrides
        }
    )

    assert not serializer.is_valid()


def test_full_day_schedule():

    serializer = ApplianceParametersSerializer(
        data={
            **VALID_APPLIANCE,
            "duration_intervals": 48,
            "original_start": 0,
            "earliest_start": 0,
            "latest_finish": 48
        }
    )

    assert serializer.is_valid()


def test_exact_operating_window():

    serializer = ApplianceParametersSerializer(
        data={
            **VALID_APPLIANCE,
            "earliest_start": 10,
            "latest_finish": 12
        }
    )

    assert serializer.is_valid()


# ==================================================
# 5. REQUIRED PARAMETERS
# ==================================================

@pytest.mark.parametrize(
    "field",
    [
        "appliance_name",
        "energy_kwh",
        "duration_intervals",
        "original_start"
    ]
)
def test_missing_appliance_parameter(field):

    data = dict(VALID_APPLIANCE)

    data.pop(field)

    serializer = ApplianceParametersSerializer(
        data=data
    )

    assert not serializer.is_valid()


def test_unsupported_appliance_parameter():

    serializer = ApplianceParametersSerializer(
        data={
            **VALID_APPLIANCE,
            "unsupported_parameter": True
        }
    )

    assert not serializer.is_valid()


# ==================================================
# 6. COMPLETE API REQUEST
# ==================================================

def test_valid_appliance_request():

    serializer = ApplianceRequestSerializer(
        data={
            "household_id": "TEST001",
            "forecast_date": "2013-11-14",
            "appliance": VALID_APPLIANCE
        }
    )

    assert serializer.is_valid()

    assert serializer.validated_data[
        "split"
    ] == "test"


def test_missing_appliance_object():

    serializer = ApplianceRequestSerializer(
        data={
            "household_id": "TEST001",
            "forecast_date": "2013-11-14"
        }
    )

    assert not serializer.is_valid()