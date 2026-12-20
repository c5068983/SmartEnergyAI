import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from services import tariff_service as service


# ==================================================
# 1. SYNTHETIC TARIFF DATASET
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

        if levels is None:
            levels = ["normal"] * 48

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
            service,
            "load_tariff_data",
            lambda split="test": dataset
        )

        return dataset

    return create


# ==================================================
# 2. TARIFF SCHEDULE RESPONSE
# ==================================================

def test_tariff_schedule_metadata(make_tariff_data):

    make_tariff_data()

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert result["status"] == "success"

    assert result["household_id"] == "TEST001"

    assert result["forecast_date"] == "2013-11-14"

    assert result["dataset_split"] == "test"

    assert result["tariff_type"] == "ToU"

    assert result["currency"] == "GBP"

    assert result["time_zone"] == "GMT"

    assert result["interval_minutes"] == 30

    assert result["number_of_intervals"] == 48


def test_tariff_interval_count(make_tariff_data):

    make_tariff_data()

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert len(result["prices"]) == 48

    assert len(result["intervals"]) == 48


def test_tariff_interval_order(make_tariff_data):

    make_tariff_data()

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert [
        item["interval"]
        for item in result["intervals"]
    ] == list(range(48))


def test_tariff_interval_timestamps(make_tariff_data):

    make_tariff_data()

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    expected = [
        f"{i // 2:02d}:{i % 2 * 30:02d}"
        for i in range(48)
    ]

    assert [
        item["time"]
        for item in result["intervals"]
    ] == expected


# ==================================================
# 3. STANDARD ELECTRICITY TARIFF
# ==================================================

def test_standard_tariff(make_tariff_data):

    make_tariff_data(
        prices=[0.14228] * 48,
        levels=["flat"] * 48,
        tariff_type="Std"
    )

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert result["tariff_type"] == "Std"

    np.testing.assert_allclose(
        result["prices"],
        [0.14228] * 48
    )

    assert all(
        item["tariff_level"] == "flat"
        for item in result["intervals"]
    )

    assert not result["summary"][
        "has_price_variation"
    ]


def test_standard_tariff_price_summary(
    make_tariff_data
):

    make_tariff_data(
        prices=[0.14228] * 48,
        levels=["flat"] * 48,
        tariff_type="Std"
    )

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    summary = result["summary"]

    assert summary[
        "minimum_price_gbp_per_kwh"
    ] == pytest.approx(0.14228)

    assert summary[
        "maximum_price_gbp_per_kwh"
    ] == pytest.approx(0.14228)

    assert summary[
        "average_price_gbp_per_kwh"
    ] == pytest.approx(0.14228)

    assert summary[
        "price_difference_gbp_per_kwh"
    ] == pytest.approx(0.0)


# ==================================================
# 4. CONSTANT TIME-OF-USE TARIFF
# ==================================================

def test_constant_tou_tariff(make_tariff_data):

    make_tariff_data()

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert result["tariff_type"] == "ToU"

    assert not result["summary"][
        "has_price_variation"
    ]

    assert result["summary"][
        "price_difference_gbp_per_kwh"
    ] == pytest.approx(0.0)


# ==================================================
# 5. VARIABLE TIME-OF-USE TARIFF
# ==================================================

@pytest.fixture
def variable_tariff(make_tariff_data):

    return make_tariff_data(

        prices=(
            [0.0399] * 12
            + [0.1176] * 24
            + [0.672] * 12
        ),

        levels=(
            ["low"] * 12
            + ["normal"] * 24
            + ["high"] * 12
        )

    )


def test_variable_tariff_detection(variable_tariff):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert result["summary"][
        "has_price_variation"
    ]


def test_variable_tariff_minimum_price(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert result["summary"][
        "minimum_price_gbp_per_kwh"
    ] == pytest.approx(0.0399)


def test_variable_tariff_maximum_price(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert result["summary"][
        "maximum_price_gbp_per_kwh"
    ] == pytest.approx(0.672)


def test_variable_tariff_average_price(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    expected = (
        12 * 0.0399
        + 24 * 0.1176
        + 12 * 0.672
    ) / 48

    assert result["summary"][
        "average_price_gbp_per_kwh"
    ] == pytest.approx(expected)


def test_variable_tariff_price_difference(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert result["summary"][
        "price_difference_gbp_per_kwh"
    ] == pytest.approx(0.6321)


def test_tariff_level_distribution(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    levels = [
        item["tariff_level"]
        for item in result["intervals"]
    ]

    assert levels.count("low") == 12

    assert levels.count("normal") == 24

    assert levels.count("high") == 12


def test_cheapest_interval_count(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert len(
        result["summary"]["cheapest_intervals"]
    ) == 12


def test_most_expensive_interval_count(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert len(
        result["summary"]["most_expensive_intervals"]
    ) == 12


# ==================================================
# 6. GBP TO PENCE CONVERSION
# ==================================================

@pytest.mark.parametrize(
    "price_gbp,expected_pence,level",
    [
        (0.0399, 3.99, "low"),
        (0.1176, 11.76, "normal"),
        (0.672, 67.20, "high"),
        (0.14228, 14.228, "flat")
    ]
)
def test_gbp_to_pence_conversion(
    make_tariff_data,
    price_gbp,
    expected_pence,
    level
):

    make_tariff_data(
        prices=[price_gbp] * 48,
        levels=[level] * 48,
        tariff_type=(
            "Std" if level == "flat" else "ToU"
        )
    )

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    for interval in result["intervals"]:

        assert interval[
            "price_gbp_per_kwh"
        ] == pytest.approx(price_gbp)

        assert interval[
            "price_pence_per_kwh"
        ] == pytest.approx(expected_pence)


# ==================================================
# 7. PRICE AND TIMESTAMP ALIGNMENT
# ==================================================

def test_prices_match_interval_records(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    interval_prices = [
        item["price_gbp_per_kwh"]
        for item in result["intervals"]
    ]

    np.testing.assert_allclose(
        result["prices"],
        interval_prices
    )


def test_tariff_transition_boundaries(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    intervals = result["intervals"]

    assert intervals[11]["time"] == "05:30"

    assert intervals[11]["tariff_level"] == "low"

    assert intervals[12]["time"] == "06:00"

    assert intervals[12]["tariff_level"] == "normal"

    assert intervals[35]["time"] == "17:30"

    assert intervals[35]["tariff_level"] == "normal"

    assert intervals[36]["time"] == "18:00"

    assert intervals[36]["tariff_level"] == "high"


def test_unsorted_tariff_records(
    variable_tariff,
    monkeypatch
):

    shuffled = variable_tariff.sample(
        frac=1,
        random_state=42
    )

    monkeypatch.setattr(
        service,
        "load_tariff_data",
        lambda split="test": shuffled
    )

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    expected = [
        f"{i // 2:02d}:{i % 2 * 30:02d}"
        for i in range(48)
    ]

    assert [
        item["time"]
        for item in result["intervals"]
    ] == expected

    np.testing.assert_allclose(
        result["prices"],
        variable_tariff["price_gbp_per_kwh"]
    )


# ==================================================
# 8. DATASET SPLIT SELECTION
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_tariff_dataset_split(
    make_tariff_data,
    monkeypatch,
    split
):

    dataset = make_tariff_data()

    loader = Mock(return_value=dataset)

    monkeypatch.setattr(
        service,
        "load_tariff_data",
        loader
    )

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14",
        split=split
    )

    assert result["dataset_split"] == split

    assert loader.call_count >= 1

    # Every request must use the correct split.
    for call in loader.call_args_list:

        requested_split = (
            call.args[0]
            if call.args
            else call.kwargs.get("split", "test")
        )

        assert requested_split == split


# ==================================================
# 9. HOUSEHOLD AND DATE VALIDATION
# ==================================================

def test_unknown_tariff_household(make_tariff_data):

    make_tariff_data()

    with pytest.raises(ValueError):

        service.get_tariff_schedule(
            "UNKNOWN001",
            "2013-11-14"
        )


def test_unavailable_tariff_date(make_tariff_data):

    make_tariff_data()

    with pytest.raises(ValueError):

        service.get_tariff_schedule(
            "TEST001",
            "2013-12-01"
        )


@pytest.mark.parametrize(
    "invalid_date",
    [
        "invalid-date",
        "2013-02-30",
        "2013-13-01",
        ""
    ]
)
def test_invalid_tariff_date(
    make_tariff_data,
    invalid_date
):

    make_tariff_data()

    with pytest.raises(ValueError):

        service.get_tariff_schedule(
            "TEST001",
            invalid_date
        )


def test_correct_household_and_date_filtering(
    make_tariff_data,
    monkeypatch
):

    original = make_tariff_data()

    other_household = original.copy()

    other_household["household_id"] = "TEST002"

    other_household["price_gbp_per_kwh"] = 0.672

    other_date = original.copy()

    other_date["timestamp"] += pd.Timedelta(days=1)

    combined = pd.concat(
        [original, other_household, other_date],
        ignore_index=True
    )

    monkeypatch.setattr(
        service,
        "load_tariff_data",
        lambda split="test": combined
    )

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert len(result["prices"]) == 48

    np.testing.assert_allclose(
        result["prices"],
        [0.1176] * 48
    )


# ==================================================
# 10. INCOMPLETE OR INVALID TARIFF RECORDS
# ==================================================

def test_missing_tariff_interval(
    make_tariff_data,
    monkeypatch
):

    dataset = make_tariff_data()

    incomplete = dataset.drop(index=0)

    monkeypatch.setattr(
        service,
        "load_tariff_data",
        lambda split="test": incomplete
    )

    with pytest.raises(ValueError):

        service.get_tariff_schedule(
            "TEST001",
            "2013-11-14"
        )


def test_duplicate_tariff_interval(make_tariff_data):

    dataset = make_tariff_data()

    dataset.loc[1, "timestamp"] = (
        dataset.loc[0, "timestamp"]
    )

    with pytest.raises(ValueError):

        service.get_tariff_schedule(
            "TEST001",
            "2013-11-14"
        )


def test_misaligned_tariff_timestamp(
    make_tariff_data
):

    dataset = make_tariff_data()

    dataset.loc[0, "timestamp"] += (
        pd.Timedelta(minutes=15)
    )

    with pytest.raises(ValueError):

        service.get_tariff_schedule(
            "TEST001",
            "2013-11-14"
        )


@pytest.mark.parametrize(
    "invalid_price",
    [-0.10, np.nan, np.inf, -np.inf]
)
def test_invalid_tariff_prices(
    make_tariff_data,
    invalid_price
):

    dataset = make_tariff_data()

    dataset.loc[0, "price_gbp_per_kwh"] = (
        invalid_price
    )

    with pytest.raises(ValueError):

        service.get_tariff_schedule(
            "TEST001",
            "2013-11-14"
        )


# ==================================================
# 11. ZERO PRICE BOUNDARY
# ==================================================

def test_zero_price_tariff(make_tariff_data):

    make_tariff_data(
        prices=[0.0] * 48,
        levels=["low"] * 48
    )

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert result["prices"] == [0.0] * 48

    assert not result["summary"][
        "has_price_variation"
    ]


# ==================================================
# 12. DATA PRESERVATION AND REPRODUCIBILITY
# ==================================================

def test_tariff_dataset_not_modified(
    variable_tariff
):

    original = variable_tariff.copy(deep=True)

    service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    pd.testing.assert_frame_equal(
        original,
        variable_tariff
    )


def test_tariff_schedule_deterministic(
    variable_tariff
):

    first = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    second = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    assert first == second


def test_tariff_json_compatibility(
    variable_tariff
):

    result = service.get_tariff_schedule(
        "TEST001",
        "2013-11-14"
    )

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result