import json

import numpy as np
import pandas as pd
import pytest

from services import appliance_service as service
from services import tariff_service


# ==================================================
# 1. SYNTHETIC TARIFF FIXTURE
# ==================================================

@pytest.fixture
def make_tariff_data(monkeypatch):

    def create(
        prices=None,
        levels=None,
        tariff_type="ToU"
    ):

        if prices is None:
            prices = [0.1176] * 48
            prices[10:12] = [0.672] * 2

        if levels is None:
            levels = ["normal"] * 48
            levels[10:12] = ["high"] * 2

        dataset = pd.DataFrame({
            "household_id": ["TEST001"] * 48,

            "timestamp": pd.date_range(
                "2013-11-14",
                periods=48,
                freq="30min"
            ),

            "tariff_type": [tariff_type] * 48,

            "tariff_level": levels,

            "price_gbp_per_kwh": prices
        })

        monkeypatch.setattr(
            tariff_service,
            "load_tariff_data",
            lambda split="test": dataset
        )

        return dataset

    return create


@pytest.fixture
def variable_tariff(make_tariff_data):

    return make_tariff_data()


def optimise(**overrides):

    parameters = {
        "household_id": "TEST001",
        "forecast_date": "2013-11-14",
        "appliance_name": "Washing Machine",
        "energy_kwh": 1.0,
        "duration_intervals": 2,
        "original_start": 10,
        "earliest_start": 0,
        "latest_finish": 48,
        "split": "test"
    }

    parameters.update(overrides)

    return service.optimise_appliance_schedule(
        **parameters
    )


# ==================================================
# 2. SUCCESSFUL APPLIANCE OPTIMISATION
# ==================================================

def test_successful_appliance_rescheduling(
    variable_tariff
):

    result = optimise()

    assert result["status"] == "success"

    assert result["feasible_alternative_schedule"] is True

    assert result["original_schedule"][
        "start_time"
    ] == "05:00"

    assert result["optimised_schedule"][
        "start_time"
    ] == "04:00"

    assert result["optimised_schedule"][
        "end_time"
    ] == "05:00"


def test_original_appliance_cost(variable_tariff):

    result = optimise()

    assert result["original_schedule"][
        "cost_gbp"
    ] == pytest.approx(0.672)


def test_optimised_appliance_cost(variable_tariff):

    result = optimise()

    assert result["optimised_schedule"][
        "cost_gbp"
    ] == pytest.approx(0.1176)


def test_appliance_saving(variable_tariff):

    result = optimise()

    assert result[
        "potential_saving_gbp"
    ] == pytest.approx(0.5544)

    original_cost = result["original_schedule"][
        "cost_gbp"
    ]

    optimised_cost = result["optimised_schedule"][
        "cost_gbp"
    ]

    assert result["potential_saving_gbp"] == (
        pytest.approx(
            original_cost - optimised_cost
        )
    )


def test_number_of_evaluated_schedules(
    variable_tariff
):

    result = optimise()

    # 48 intervals, with a duration of 2:
    # 48 - 2 + 1 = 47 feasible start positions.

    assert result["evaluated_schedules"] == 47


# ==================================================
# 3. ENERGY AND DURATION CALCULATIONS
# ==================================================

@pytest.mark.parametrize(
    "energy",
    [0.5, 1.0, 2.0, 3.0]
)
def test_appliance_energy_cost_scaling(
    variable_tariff,
    energy
):

    result = optimise(energy_kwh=energy)

    assert result["original_schedule"][
        "cost_gbp"
    ] == pytest.approx(energy * 0.672)

    assert result["optimised_schedule"][
        "cost_gbp"
    ] == pytest.approx(energy * 0.1176)

    assert result[
        "potential_saving_gbp"
    ] == pytest.approx(energy * 0.5544)


@pytest.mark.parametrize(
    "duration",
    [1, 2, 4, 6]
)
def test_appliance_duration_preserved(
    variable_tariff,
    duration
):

    result = optimise(
        duration_intervals=duration
    )

    assert result["duration_minutes"] == (
        duration * 30
    )

    for key in [
        "original_schedule",
        "optimised_schedule"
    ]:

        schedule = result[key]

        assert (
            schedule["end_interval"]
            - schedule["start_interval"]
        ) == duration


def test_appliance_crossing_tariff_boundary(
    variable_tariff
):

    result = optimise(
        original_start=9,
        duration_intervals=2,
        energy_kwh=1.0
    )

    # Half of the energy is consumed at the
    # normal price and half at the high price.

    expected = (
        0.5 * 0.1176
        + 0.5 * 0.672
    )

    assert result["original_schedule"][
        "cost_gbp"
    ] == pytest.approx(expected)


# ==================================================
# 4. PERMITTED OPERATING HOURS
# ==================================================

def test_restricted_appliance_hours(
    variable_tariff
):

    result = optimise(
        earliest_start=10,
        latest_finish=12
    )

    assert result[
        "feasible_alternative_schedule"
    ] is False

    assert result["potential_saving_gbp"] == 0

    assert result["evaluated_schedules"] == 1

    assert result["original_schedule"] == (
        result["optimised_schedule"]
    )


def test_optimised_schedule_respects_constraints(
    variable_tariff
):

    result = optimise(
        earliest_start=9,
        latest_finish=18
    )

    schedule = result["optimised_schedule"]

    assert schedule["start_interval"] >= 9

    assert schedule["end_interval"] <= 18

    assert schedule["start_time"] == "06:00"

    assert result[
        "potential_saving_gbp"
    ] == pytest.approx(0.5544)


def test_original_schedule_already_cheapest(
    variable_tariff
):

    result = optimise(
        original_start=0
    )

    assert result[
        "feasible_alternative_schedule"
    ] is False

    assert result["potential_saving_gbp"] == 0

    assert result["optimised_schedule"][
        "start_interval"
    ] == 0


# ==================================================
# 5. CONSTANT AND ZERO-PRICE TARIFFS
# ==================================================

@pytest.mark.parametrize(
    "tariff_type,level,price",
    [
        ("Std", "flat", 0.14228),
        ("ToU", "normal", 0.1176),
        ("ToU", "high", 0.672),
        ("ToU", "low", 0.0)
    ]
)
def test_constant_tariff_no_rescheduling(
    make_tariff_data,
    tariff_type,
    level,
    price
):

    make_tariff_data(
        prices=[price] * 48,
        levels=[level] * 48,
        tariff_type=tariff_type
    )

    result = optimise()

    assert result[
        "feasible_alternative_schedule"
    ] is False

    assert result["potential_saving_gbp"] == 0

    assert result["original_schedule"] == (
        result["optimised_schedule"]
    )

    assert result["original_schedule"][
        "cost_gbp"
    ] == pytest.approx(price)


# ==================================================
# 6. DETERMINISTIC SCHEDULE SELECTION
# ==================================================

def test_nearest_cheapest_schedule(
    variable_tariff
):

    result = optimise(
        original_start=11,
        duration_intervals=1
    )

    # The nearest inexpensive interval is
    # interval 12, corresponding to 06:00.

    assert result["optimised_schedule"][
        "start_interval"
    ] == 12


def test_equal_distance_tie_breaking(
    variable_tariff
):

    result = optimise()

    # Start positions 8 and 12 have equal costs
    # and equal distance from original position 10.
    # The earlier start should be selected.

    assert result["optimised_schedule"][
        "start_interval"
    ] == 8


def test_schedule_optimisation_deterministic(
    variable_tariff
):

    assert optimise() == optimise()


# ==================================================
# 7. GLOBAL COST MINIMUM VERIFICATION
# ==================================================

@pytest.mark.parametrize(
    "duration",
    [1, 2, 4, 8]
)
def test_optimised_schedule_is_global_minimum(
    variable_tariff,
    duration
):

    result = optimise(
        duration_intervals=duration
    )

    prices = variable_tariff[
        "price_gbp_per_kwh"
    ].to_numpy()

    energy_per_interval = 1.0 / duration

    # Independently calculate the cost of every
    # possible contiguous appliance schedule.

    candidate_costs = [

        sum(
            prices[start:start + duration]
        ) * energy_per_interval

        for start in range(
            48 - duration + 1
        )

    ]

    expected_minimum = min(candidate_costs)

    assert result["optimised_schedule"][
        "cost_gbp"
    ] == pytest.approx(expected_minimum)


# ==================================================
# 8. BOUNDARY CONDITIONS
# ==================================================

def test_midnight_start(variable_tariff):

    result = optimise(
        original_start=0
    )

    assert result["original_schedule"][
        "start_time"
    ] == "00:00"


def test_end_of_day_schedule(variable_tariff):

    result = optimise(
        original_start=46,
        duration_intervals=2
    )

    assert result["original_schedule"][
        "end_interval"
    ] == 48

    assert result["original_schedule"][
        "duration_minutes"
    ] == 60


def test_full_day_appliance_schedule(
    variable_tariff
):

    result = optimise(
        original_start=0,
        duration_intervals=48
    )

    assert result["evaluated_schedules"] == 1

    assert result["duration_minutes"] == 1440

    assert result["potential_saving_gbp"] == 0

    assert result[
        "feasible_alternative_schedule"
    ] is False


# ==================================================
# 9. INVALID ENERGY INPUTS
# ==================================================

@pytest.mark.parametrize(
    "energy",
    [0, -1, np.nan, np.inf, -np.inf]
)
def test_invalid_appliance_energy(
    variable_tariff,
    energy
):

    with pytest.raises(ValueError):

        optimise(energy_kwh=energy)


# ==================================================
# 10. INVALID SCHEDULING PARAMETERS
# ==================================================

@pytest.mark.parametrize(
    "overrides",
    [
        {"duration_intervals": 0},

        {"duration_intervals": -1},

        {"duration_intervals": 49},

        {"original_start": -1},

        {"original_start": 47},

        {"original_start": 48},

        {"earliest_start": -1},

        {"latest_finish": 49},

        {"earliest_start": 11},

        {"latest_finish": 11},

        {
            "earliest_start": 20,
            "latest_finish": 10
        }
    ]
)
def test_invalid_scheduling_parameters(
    variable_tariff,
    overrides
):

    with pytest.raises(ValueError):

        optimise(**overrides)


@pytest.mark.parametrize(
    "name",
    ["", "   "]
)
def test_invalid_appliance_name(
    variable_tariff,
    name
):

    with pytest.raises(ValueError):

        optimise(appliance_name=name)


# ==================================================
# 11. RESPONSE METADATA
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_appliance_response_metadata(
    variable_tariff,
    split
):

    result = optimise(split=split)

    assert result["household_id"] == "TEST001"

    assert result["forecast_date"] == "2013-11-14"

    assert result["dataset_split"] == split

    assert result["appliance_name"] == (
        "Washing Machine"
    )

    assert result["tariff_type"] == "ToU"

    assert result["energy_kwh"] == 1.0

    assert result["time_zone"] == "GMT"

    assert result["duration_minutes"] == 60


# ==================================================
# 12. DATA PRESERVATION AND JSON COMPATIBILITY
# ==================================================

def test_tariff_data_not_modified(
    variable_tariff
):

    original = variable_tariff.copy(deep=True)

    optimise()

    pd.testing.assert_frame_equal(
        variable_tariff,
        original
    )


def test_appliance_response_json(
    variable_tariff
):

    result = optimise()

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result