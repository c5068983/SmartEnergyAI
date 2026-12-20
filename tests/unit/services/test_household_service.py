import json
from unittest.mock import Mock

import numpy as np
import pytest

from services import household_service as service


# ==================================================
# 1. SYNTHETIC HOUSEHOLD DATASET
# ==================================================

@pytest.fixture
def mock_dataset(monkeypatch):

    dataset = {

        "X": np.array([
            [0.10] * 48,
            [0.20] * 48,
            [0.30] * 48,
            [0.40] * 48
        ], dtype=np.float32),

        "y": np.array([
            [0.15] * 48,
            [0.25] * 48,
            [0.35] * 48,
            [0.45] * 48
        ], dtype=np.float32),

        "household_ids": np.array([
            "TEST001",
            "TEST001",
            "TEST002",
            "TEST003"
        ]),

        "forecast_starts": np.array([
            "2013-11-14T00:00:00",
            "2013-11-15T00:00:00",
            "2013-11-14T00:00:00",
            "2013-11-16T00:00:00"
        ], dtype="datetime64[us]")

    }

    def load_mock_dataset(split="test"):

        return dataset

    monkeypatch.setattr(
        service,
        "load_dataset",
        load_mock_dataset
    )

    return dataset


# ==================================================
# 2. HOUSEHOLD RETRIEVAL
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_get_households(mock_dataset, split):

    result = service.get_households(split=split)

    assert result["total_households"] == 3

    households = {

        item["household_id"]: item["available_days"]

        for item in result["households"]

    }

    assert households == {
        "TEST001": 2,
        "TEST002": 1,
        "TEST003": 1
    }


def test_unique_household_identifiers(mock_dataset):

    result = service.get_households()

    identifiers = [
        item["household_id"]
        for item in result["households"]
    ]

    assert len(identifiers) == len(set(identifiers))


def test_household_available_day_count(mock_dataset):

    result = service.get_households()

    total_days = sum(
        item["available_days"]
        for item in result["households"]
    )

    assert total_days == 4


# ==================================================
# 3. AVAILABLE FORECAST DATES
# ==================================================

def test_multiple_available_dates(mock_dataset):

    result = service.get_available_dates(
        "TEST001"
    )

    assert result["household_id"] == "TEST001"

    assert result["total_available_days"] == 2

    assert result["available_dates"] == [
        "2013-11-14",
        "2013-11-15"
    ]


def test_single_available_date(mock_dataset):

    result = service.get_available_dates(
        "TEST003"
    )

    assert result["total_available_days"] == 1

    assert result["available_dates"] == [
        "2013-11-16"
    ]


def test_dates_belong_to_selected_household(
    mock_dataset
):

    result = service.get_available_dates(
        "TEST002"
    )

    assert result["available_dates"] == [
        "2013-11-14"
    ]

    assert "2013-11-15" not in (
        result["available_dates"]
    )


# ==================================================
# 4. HISTORICAL CONSUMPTION RETRIEVAL
# ==================================================

@pytest.mark.parametrize(
    "household_id,forecast_date,expected",
    [
        ("TEST001", "2013-11-14", 0.10),
        ("TEST001", "2013-11-15", 0.20),
        ("TEST002", "2013-11-14", 0.30),
        ("TEST003", "2013-11-16", 0.40)
    ]
)
def test_correct_household_history(
    mock_dataset,
    household_id,
    forecast_date,
    expected
):

    result = service.get_household_history(
        household_id,
        forecast_date
    )

    assert result["household_id"] == household_id

    assert result["forecast_date"] == forecast_date

    assert result["number_of_readings"] == 48

    assert len(result["history"]) == 48

    np.testing.assert_allclose(
        result["history"],
        [expected] * 48,
        atol=1e-7
    )

    assert result[
        "previous_day_consumption_kwh"
    ] == pytest.approx(expected * 48)


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_history_dataset_split(
    mock_dataset,
    monkeypatch,
    split
):

    mock_loader = Mock(
        return_value=mock_dataset
    )

    monkeypatch.setattr(
        service,
        "load_dataset",
        mock_loader
    )

    result = service.get_household_history(
        "TEST001",
        "2013-11-14",
        split=split
    )

    # Verify the actual response field.
    assert result["split"] == split

    # Verify that every dataset request uses
    # the selected split.
    assert mock_loader.call_count >= 1

    for call in mock_loader.call_args_list:

        selected_split = (
            call.args[0]
            if call.args
            else call.kwargs.get("split", "test")
        )

        assert selected_split == split

    assert result["household_id"] == "TEST001"

    assert result["number_of_readings"] == 48

    np.testing.assert_allclose(
        result["history"],
        mock_dataset["X"][0]
    )

def test_history_does_not_use_future_consumption(
    mock_dataset
):

    result = service.get_household_history(
        "TEST001",
        "2013-11-14"
    )

    # Historical inputs contain 0.10 kWh,
    # whereas future targets contain 0.15 kWh.

    np.testing.assert_allclose(
        result["history"],
        mock_dataset["X"][0]
    )

    assert not np.allclose(
        result["history"],
        mock_dataset["y"][0]
    )


# ==================================================
# 5. INVALID INPUT VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["unknown", "", "production"]
)
def test_invalid_dataset_split(split):

    # Use the real loader to verify split validation.

    with pytest.raises(ValueError):

        service.load_dataset(split)


def test_unknown_household(mock_dataset):

    with pytest.raises(ValueError):

        service.get_household_history(
            "UNKNOWN001",
            "2013-11-14"
        )


def test_unavailable_forecast_date(mock_dataset):

    with pytest.raises(ValueError):

        service.get_household_history(
            "TEST001",
            "2013-12-01"
        )


def test_invalid_forecast_date(mock_dataset):

    with pytest.raises(ValueError):

        service.get_household_history(
            "TEST001",
            "invalid-date"
        )


def test_correct_household_wrong_date(
    mock_dataset
):

    # This date exists, but not for TEST003.

    with pytest.raises(ValueError):

        service.get_household_history(
            "TEST003",
            "2013-11-14"
        )


# ==================================================
# 6. FORECASTING SERVICE INTEGRATION
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["cnn", "random_forest", "baseline", "both"]
)
def test_forecast_household_model_selection(
    mock_dataset,
    monkeypatch,
    model
):

    mock_forecast = Mock(
        return_value={
            "status": "success",
            "selected_model": model,
            "forecasts": {}
        }
    )

    monkeypatch.setattr(
        service,
        "forecast_consumption",
        mock_forecast
    )

    result = service.forecast_household(
        "TEST001",
        "2013-11-14",
        model=model
    )

    assert result["household_id"] == "TEST001"

    assert result["forecast_date"] == "2013-11-14"

    assert result["dataset_split"] == "test"

    assert result["selected_model"] == model

    mock_forecast.assert_called_once()

    call = mock_forecast.call_args

    # Support positional or keyword argument passing.

    supplied_history = (
        call.args[0]
        if call.args
        else call.kwargs["history"]
    )

    supplied_model = call.kwargs.get(
        "model",
        call.args[1] if len(call.args) > 1 else None
    )

    np.testing.assert_allclose(
        supplied_history,
        [0.10] * 48
    )

    assert supplied_model == model


def test_household_persistence_forecast(mock_dataset):

    result = service.forecast_household(
        "TEST001",
        "2013-11-14",
        model="baseline"
    )

    predictions = result["forecasts"]["baseline"][
        "predictions"
    ]

    assert len(predictions) == 48

    np.testing.assert_allclose(
        predictions,
        [0.10] * 48
    )


def test_invalid_household_forecast_model(
    mock_dataset
):

    with pytest.raises(ValueError):

        service.forecast_household(
            "TEST001",
            "2013-11-14",
            model="unknown"
        )


# ==================================================
# 7. DATA PRESERVATION
# ==================================================

def test_original_dataset_not_modified(
    mock_dataset
):

    original_X = mock_dataset["X"].copy()

    original_y = mock_dataset["y"].copy()

    service.get_household_history(
        "TEST001",
        "2013-11-14"
    )

    service.forecast_household(
        "TEST001",
        "2013-11-14",
        model="baseline"
    )

    np.testing.assert_array_equal(
        mock_dataset["X"],
        original_X
    )

    np.testing.assert_array_equal(
        mock_dataset["y"],
        original_y
    )


def test_repeated_history_retrieval(
    mock_dataset
):

    first = service.get_household_history(
        "TEST001",
        "2013-11-14"
    )

    second = service.get_household_history(
        "TEST001",
        "2013-11-14"
    )

    assert first == second


# ==================================================
# 8. JSON RESPONSE COMPATIBILITY
# ==================================================

def test_household_list_json(mock_dataset):

    result = service.get_households()

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


def test_available_dates_json(mock_dataset):

    result = service.get_available_dates(
        "TEST001"
    )

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


def test_household_history_json(mock_dataset):

    result = service.get_household_history(
        "TEST001",
        "2013-11-14"
    )

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


def test_household_forecast_json(mock_dataset):

    result = service.forecast_household(
        "TEST001",
        "2013-11-14",
        model="baseline"
    )

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result