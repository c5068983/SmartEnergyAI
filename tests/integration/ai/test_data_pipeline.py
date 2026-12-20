import json

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

SPLIT_DIR = ROOT_DIR / "data/splits"

WINDOW_DIR = SPLIT_DIR / "forecast_windows"

CLASSIFICATION_DIR = SPLIT_DIR / "classification"

SPLITS = ("train", "validation", "test")

WINDOW_SIZE = 48

SPLIT_PERIODS = {
    "train": ("2013-01-01", "2013-09-13"),
    "validation": ("2013-09-14", "2013-11-07"),
    "test": ("2013-11-08", "2013-12-31")
}


# ==================================================
# 2. ACTUAL DATASET FIXTURES
# ==================================================

@pytest.fixture(scope="module")
def split_datasets():

    datasets = {}

    for split in SPLITS:

        path = SPLIT_DIR / f"{split}.parquet"

        if split == "validation" and not path.exists():

            path = SPLIT_DIR / "val.parquet"

        assert path.exists(), (
            f"Missing dataset: {path}"
        )

        datasets[split] = pd.read_parquet(
            path,
            columns=[
                "household_id",
                "timestamp",
                "consumption_kwh",
                "price_gbp_per_kwh",
                "cost_gbp"
            ]
        )

    return datasets


@pytest.fixture(scope="module")
def forecasting_windows():

    datasets = {}

    for split in SPLITS:

        path = WINDOW_DIR / f"{split}_windows.npz"

        assert path.exists(), (
            f"Missing forecasting windows: {path}"
        )

        with np.load(path, allow_pickle=False) as data:

            datasets[split] = {
                key: data[key]
                for key in [
                    "X",
                    "y",
                    "household_id",
                    "forecast_start"
                ]
            }

    return datasets


@pytest.fixture(scope="module")
def classification_metadata():

    path = (
        CLASSIFICATION_DIR
        / "classification_metadata.json"
    )

    assert path.exists(), (
        f"Missing classification metadata: {path}"
    )

    with path.open(encoding="utf-8") as file:

        return json.load(file)


# ==================================================
# 3. TEMPORAL DATASET SPLITTING
# ==================================================

@pytest.mark.parametrize("split", SPLITS)
def test_dataset_not_empty(
    split_datasets,
    split
):

    assert not split_datasets[split].empty


@pytest.mark.parametrize("split", SPLITS)
def test_dataset_date_boundaries(
    split_datasets,
    split
):

    dataset = split_datasets[split]

    start, end = SPLIT_PERIODS[split]

    expected_start = pd.Timestamp(start)

    expected_end = (
        pd.Timestamp(end)
        + pd.Timedelta(hours=23, minutes=30)
    )

    assert dataset["timestamp"].min() == (
        expected_start
    )

    assert dataset["timestamp"].max() == (
        expected_end
    )


def test_no_temporal_split_overlap(split_datasets):

    train = split_datasets["train"]

    validation = split_datasets["validation"]

    test = split_datasets["test"]

    assert train["timestamp"].max() < (
        validation["timestamp"].min()
    )

    assert validation["timestamp"].max() < (
        test["timestamp"].min()
    )


def test_same_household_population(split_datasets):

    train_households = set(
        split_datasets["train"]["household_id"]
    )

    validation_households = set(
        split_datasets["validation"]["household_id"]
    )

    test_households = set(
        split_datasets["test"]["household_id"]
    )

    assert len(train_households) > 0

    assert train_households == validation_households

    assert train_households == test_households


# ==================================================
# 4. PROCESSED DATA INTEGRITY
# ==================================================

@pytest.mark.parametrize("split", SPLITS)
def test_no_duplicate_household_timestamps(
    split_datasets,
    split
):

    dataset = split_datasets[split]

    assert not dataset.duplicated(
        subset=["household_id", "timestamp"]
    ).any()


@pytest.mark.parametrize("split", SPLITS)
def test_complete_household_timestamp_grid(
    split_datasets,
    split
):

    dataset = split_datasets[split]

    start, end = SPLIT_PERIODS[split]

    number_of_days = (
        pd.Timestamp(end) - pd.Timestamp(start)
    ).days + 1

    expected_rows = number_of_days * 48

    household_counts = dataset.groupby(
        "household_id"
    ).size()

    assert (household_counts == expected_rows).all()


@pytest.mark.parametrize("split", SPLITS)
def test_half_hour_timestamp_alignment(
    split_datasets,
    split
):

    dataset = split_datasets[split]

    timestamps = dataset["timestamp"].dt

    assert dataset["timestamp"].notna().all()

    assert timestamps.minute.isin([0, 30]).all()

    assert (timestamps.second == 0).all()

    assert (timestamps.microsecond == 0).all()

    assert (timestamps.nanosecond == 0).all()


@pytest.mark.parametrize("split", SPLITS)
def test_valid_recorded_consumption(
    split_datasets,
    split
):

    dataset = split_datasets[split]

    # Missing readings are permitted in the
    # processed timestamp grid.

    consumption = dataset[
        "consumption_kwh"
    ].dropna().to_numpy()

    assert len(consumption) > 0

    assert np.isfinite(consumption).all()

    assert np.all(consumption >= 0)


def test_training_consumption_has_no_missing_values(
    split_datasets
):

    assert split_datasets["train"][
        "consumption_kwh"
    ].notna().all()


@pytest.mark.parametrize("split", SPLITS)
def test_valid_electricity_prices(
    split_datasets,
    split
):

    prices = split_datasets[split][
        "price_gbp_per_kwh"
    ].to_numpy(dtype=np.float64)

    assert np.isfinite(prices).all()

    assert np.all(prices >= 0)


@pytest.mark.parametrize("split", SPLITS)
def test_processed_electricity_cost_calculation(
    split_datasets,
    split
):

    dataset = split_datasets[split]

    valid = dataset["consumption_kwh"].notna()

    expected = (
        dataset.loc[valid, "consumption_kwh"]
        * dataset.loc[valid, "price_gbp_per_kwh"]
    ).to_numpy(dtype=np.float64)

    actual = dataset.loc[
        valid, "cost_gbp"
    ].to_numpy(dtype=np.float64)

    assert np.isfinite(actual).all()

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-6,
        atol=1e-8
    )


# ==================================================
# 5. FORECASTING WINDOW INTEGRITY
# ==================================================

@pytest.mark.parametrize("split", SPLITS)
def test_forecasting_window_dimensions(
    forecasting_windows,
    split
):

    dataset = forecasting_windows[split]

    X = dataset["X"]

    y = dataset["y"]

    assert X.ndim == 2

    assert y.ndim == 2

    assert X.shape == y.shape

    assert X.shape[1] == WINDOW_SIZE

    assert X.shape[0] > 0


@pytest.mark.parametrize("split", SPLITS)
def test_forecasting_window_metadata_alignment(
    forecasting_windows,
    split
):

    dataset = forecasting_windows[split]

    number_of_samples = len(dataset["X"])

    assert len(dataset["y"]) == number_of_samples

    assert dataset["household_id"].shape == (
        number_of_samples,
    )

    assert dataset["forecast_start"].shape == (
        number_of_samples,
    )


@pytest.mark.parametrize("split", SPLITS)
def test_forecasting_window_data_types(
    forecasting_windows,
    split
):

    dataset = forecasting_windows[split]

    assert dataset["X"].dtype == np.float32

    assert dataset["y"].dtype == np.float32

    assert np.issubdtype(
        dataset["forecast_start"].dtype,
        np.datetime64
    )


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("key", ["X", "y"])
def test_forecasting_windows_contain_valid_values(
    forecasting_windows,
    split,
    key
):

    values = forecasting_windows[split][key]

    assert np.isfinite(values).all()

    assert np.all(values >= 0)


@pytest.mark.parametrize("split", SPLITS)
def test_unique_forecasting_windows(
    forecasting_windows,
    split
):

    dataset = forecasting_windows[split]

    metadata = pd.DataFrame({
        "household_id": dataset["household_id"],
        "forecast_start": dataset["forecast_start"]
    })

    assert not metadata.duplicated().any()


@pytest.mark.parametrize("split", SPLITS)
def test_forecasting_windows_start_at_midnight(
    forecasting_windows,
    split
):

    timestamps = forecasting_windows[split][
        "forecast_start"
    ]

    assert not np.isnat(timestamps).any()

    dates = timestamps.astype("datetime64[D]")

    assert np.all(timestamps == dates)


# ==================================================
# 6. FORECASTING DATA LEAKAGE PREVENTION
# ==================================================

@pytest.mark.parametrize("split", SPLITS)
def test_forecasting_targets_remain_in_split(
    forecasting_windows,
    split
):

    dataset = forecasting_windows[split]

    forecast_starts = dataset["forecast_start"]

    start, end = SPLIT_PERIODS[split]

    split_start = np.datetime64(start)

    split_end = (
        np.datetime64(end)
        + np.timedelta64(1, "D")
    )

    forecast_ends = (
        forecast_starts
        + np.timedelta64(1, "D")
    )

    assert np.all(
        forecast_starts >= split_start
    )

    assert np.all(
        forecast_ends <= split_end
    )


def test_forecasting_windows_temporally_separated(
    forecasting_windows
):

    train = forecasting_windows["train"][
        "forecast_start"
    ]

    validation = forecasting_windows["validation"][
        "forecast_start"
    ]

    test = forecasting_windows["test"][
        "forecast_start"
    ]

    assert train.max() < validation.min()

    assert validation.max() < test.min()


@pytest.mark.parametrize("split", SPLITS)
def test_forecasting_households_exist_in_dataset(
    forecasting_windows,
    split_datasets,
    split
):

    window_households = set(
        forecasting_windows[split]["household_id"]
    )

    source_households = set(
        split_datasets[split]["household_id"]
    )

    assert window_households.issubset(
        source_households
    )


# ==================================================
# 7. VERIFY WINDOWS AGAINST ORIGINAL READINGS
# ==================================================

@pytest.mark.parametrize("split", SPLITS)
def test_window_history_and_target_alignment(
    forecasting_windows,
    split_datasets,
    split
):

    dataset = forecasting_windows[split]

    number_of_samples = len(dataset["X"])

    # Test boundary samples and reproducibly
    # selected random samples.

    random_generator = np.random.default_rng(42)

    indices = np.unique(
        np.concatenate([
            [0, number_of_samples - 1],
            random_generator.choice(
                number_of_samples,
                size=min(10, number_of_samples),
                replace=False
            )
        ])
    )

    for index in indices:

        household_id = dataset[
            "household_id"
        ][index]

        forecast_start = pd.Timestamp(
            dataset["forecast_start"][index]
        )

        history_start = (
            forecast_start
            - pd.Timedelta(days=1)
        )

        forecast_end = (
            forecast_start
            + pd.Timedelta(days=1)
        )

        readings = []

        # Previous-day history can legitimately
        # come from the preceding dataset split.

        for source in split_datasets.values():

            mask = (
                (source["household_id"] == household_id)
                & (source["timestamp"] >= history_start)
                & (source["timestamp"] < forecast_end)
            )

            readings.append(
                source.loc[
                    mask,
                    ["timestamp", "consumption_kwh"]
                ]
            )

        combined = pd.concat(
            readings,
            ignore_index=True
        ).sort_values("timestamp")

        assert len(combined) == 96

        expected_timestamps = pd.date_range(
            history_start,
            periods=96,
            freq="30min"
        )

        np.testing.assert_array_equal(
            combined["timestamp"].to_numpy(
                dtype="datetime64[us]"
            ),
            expected_timestamps.to_numpy(
                dtype="datetime64[us]"
            )
        )

        consumption = combined[
            "consumption_kwh"
        ].to_numpy(dtype=np.float32)

        expected_history = consumption[:48]

        expected_target = consumption[48:]

        np.testing.assert_allclose(
            dataset["X"][index],
            expected_history,
            rtol=1e-6,
            atol=1e-7
        )

        np.testing.assert_allclose(
            dataset["y"][index],
            expected_target,
            rtol=1e-6,
            atol=1e-7
        )


# ==================================================
# 8. CLASSIFICATION THRESHOLD VERIFICATION
# ==================================================

def test_classification_threshold_order(
    classification_metadata
):

    lower = classification_metadata[
        "lower_threshold_kwh"
    ]

    upper = classification_metadata[
        "upper_threshold_kwh"
    ]

    assert np.isfinite(lower)

    assert np.isfinite(upper)

    assert 0 <= lower < upper


def test_classification_thresholds_use_training_only(
    forecasting_windows,
    classification_metadata
):

    training_targets = forecasting_windows[
        "train"
    ]["y"]

    expected_lower, expected_upper = np.quantile(
        training_targets,
        [1 / 3, 2 / 3]
    )

    assert classification_metadata[
        "lower_threshold_kwh"
    ] == pytest.approx(
        expected_lower,
        abs=1e-7
    )

    assert classification_metadata[
        "upper_threshold_kwh"
    ] == pytest.approx(
        expected_upper,
        abs=1e-7
    )


def test_classification_metadata(
    classification_metadata
):

    assert classification_metadata[
        "class_names"
    ] == ["LOW", "MEDIUM", "HIGH"]

    assert classification_metadata[
        "number_of_features"
    ] == 10

    assert len(
        classification_metadata["feature_names"]
    ) == 10

    assert classification_metadata[
        "window_size"
    ] == 48

    assert classification_metadata[
        "interval_minutes"
    ] == 30


# ==================================================
# 9. CLASSIFICATION DATASET INTEGRITY
# ==================================================

@pytest.mark.parametrize("split", SPLITS)
def test_classification_dataset_alignment(
    forecasting_windows,
    split
):

    path = (
        CLASSIFICATION_DIR
        / f"{split}_classification.npz"
    )

    assert path.exists()

    forecasting = forecasting_windows[split]

    number_of_windows = len(forecasting["X"])

    expected_rows = number_of_windows * 48

    with np.load(path, allow_pickle=False) as data:

        assert data["X"].shape == (
            expected_rows, 10
        )

        assert data["y"].shape == (
            expected_rows,
        )

        np.testing.assert_array_equal(
            data["household_id"],
            forecasting["household_id"]
        )

        np.testing.assert_array_equal(
            data["forecast_start"],
            forecasting["forecast_start"]
        )

        assert np.isfinite(data["X"]).all()

        assert np.isin(
            data["y"],
            [0, 1, 2]
        ).all()


@pytest.mark.parametrize("split", SPLITS)
def test_classification_labels_match_actual_targets(
    forecasting_windows,
    classification_metadata,
    split
):

    lower = classification_metadata[
        "lower_threshold_kwh"
    ]

    upper = classification_metadata[
        "upper_threshold_kwh"
    ]

    targets = forecasting_windows[split][
        "y"
    ].reshape(-1)

    expected_labels = np.searchsorted(
        [lower, upper],
        targets,
        side="right"
    ).astype(np.int8)

    path = (
        CLASSIFICATION_DIR
        / f"{split}_classification.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        np.testing.assert_array_equal(
            data["y"],
            expected_labels
        )


@pytest.mark.parametrize("split", SPLITS)
def test_classification_features_use_historical_inputs(
    forecasting_windows,
    classification_metadata,
    split
):

    feature_index = classification_metadata[
        "feature_names"
    ].index(
        "previous_day_same_interval"
    )

    history = forecasting_windows[split][
        "X"
    ].reshape(-1)

    path = (
        CLASSIFICATION_DIR
        / f"{split}_classification.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        features = data["X"]

        np.testing.assert_allclose(
            features[:, feature_index],
            history,
            rtol=1e-6,
            atol=1e-7
        )