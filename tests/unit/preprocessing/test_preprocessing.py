import numpy as np
import pytest

from models.classification import prepare_classification as prep


# ==================================================
# 1. SYNTHETIC DATA FIXTURES
# ==================================================

@pytest.fixture
def history():

    return np.linspace(
        0.01,
        0.48,
        48,
        dtype=np.float32
    ).reshape(1, 48)


@pytest.fixture
def forecast_starts():

    return np.array(
        ["2013-11-11T00:00:00"],
        dtype="datetime64[us]"
    )


@pytest.fixture
def features(history, forecast_starts):

    return prep.create_features(
        history,
        forecast_starts
    )


def feature_index(name):

    return prep.FEATURE_NAMES.index(name)


# ==================================================
# 2. TRAINING CLASS THRESHOLDS
# ==================================================

def test_calculate_thresholds():

    targets = np.linspace(
        0.01,
        0.90,
        96,
        dtype=np.float32
    ).reshape(2, 48)

    lower, upper = prep.calculate_thresholds(targets)

    assert lower == pytest.approx(
        np.quantile(targets, 1 / 3)
    )

    assert upper == pytest.approx(
        np.quantile(targets, 2 / 3)
    )

    assert lower < upper


def test_constant_consumption_thresholds():

    targets = np.full(
        (2, 48),
        0.10,
        dtype=np.float32
    )

    with pytest.raises(ValueError):

        prep.calculate_thresholds(targets)


def test_thresholds_are_deterministic():

    targets = np.arange(
        96,
        dtype=np.float32
    ).reshape(2, 48)

    first = prep.calculate_thresholds(targets)

    second = prep.calculate_thresholds(targets)

    assert first == second


# ==================================================
# 3. CONSUMPTION CLASSIFICATION LABELS
# ==================================================

@pytest.mark.parametrize(
    "consumption,expected",
    [
        (0.000, 0),
        (0.124, 0),
        (0.125, 1),
        (0.126, 1),
        (0.249, 1),
        (0.250, 2),
        (0.251, 2),
        (5.000, 2)
    ]
)
def test_classification_boundaries(
    consumption,
    expected
):

    # Exactly representable thresholds are used
    # to avoid floating-point boundary ambiguity.
    labels = prep.create_labels(
        np.array([consumption]),
        0.125,
        0.250
    )

    assert int(labels[0]) == expected


def test_label_shape_preserved():

    consumption = np.array([
        [0.01, 0.15, 0.30],
        [0.05, 0.20, 0.50]
    ])

    labels = prep.create_labels(
        consumption,
        0.125,
        0.250
    )

    assert labels.shape == consumption.shape

    assert np.array_equal(
        labels,
        [[0, 1, 2], [0, 1, 2]]
    )


def test_valid_class_identifiers():

    consumption = np.linspace(0, 1, 100)

    labels = prep.create_labels(
        consumption,
        0.125,
        0.250
    )

    assert set(np.unique(labels)) == {0, 1, 2}


def test_label_data_type():

    labels = prep.create_labels(
        np.array([0.01, 0.15, 0.30]),
        0.125,
        0.250
    )

    assert labels.dtype == np.int8


# ==================================================
# 4. FEATURE STRUCTURE
# ==================================================

def test_number_of_features():

    assert len(prep.FEATURE_NAMES) == 10


def test_unique_feature_names():

    assert len(prep.FEATURE_NAMES) == len(
        set(prep.FEATURE_NAMES)
    )


def test_single_window_feature_shape(features):

    assert features.shape == (48, 10)


def test_multiple_window_feature_shape(
    history,
    forecast_starts
):

    multiple_history = np.repeat(
        history,
        3,
        axis=0
    )

    multiple_dates = np.repeat(
        forecast_starts,
        3
    )

    result = prep.create_features(
        multiple_history,
        multiple_dates
    )

    assert result.shape == (144, 10)


def test_feature_data_type(features):

    assert features.dtype == np.float32


def test_features_are_finite(features):

    assert np.isfinite(features).all()


# ==================================================
# 5. HISTORICAL CONSUMPTION FEATURES
# ==================================================

def test_previous_day_same_interval(
    history,
    features
):

    index = feature_index(
        "previous_day_same_interval"
    )

    np.testing.assert_allclose(
        features[:, index],
        history[0]
    )


def test_previous_day_preceding_interval(
    history,
    features
):

    index = feature_index(
        "previous_day_preceding_interval"
    )

    expected = np.concatenate([
        history[0, :1],
        history[0, :-1]
    ])

    np.testing.assert_allclose(
        features[:, index],
        expected
    )


def test_previous_day_following_interval(
    history,
    features
):

    index = feature_index(
        "previous_day_following_interval"
    )

    expected = np.concatenate([
        history[0, 1:],
        history[0, -1:]
    ])

    np.testing.assert_allclose(
        features[:, index],
        expected
    )


def test_previous_day_mean(
    history,
    features
):

    index = feature_index(
        "previous_day_mean"
    )

    np.testing.assert_allclose(
        features[:, index],
        history.mean(),
        atol=1e-7
    )


def test_previous_day_standard_deviation(
    history,
    features
):

    index = feature_index(
        "previous_day_std"
    )

    np.testing.assert_allclose(
        features[:, index],
        history.std(),
        atol=1e-7
    )


def test_previous_day_maximum(
    history,
    features
):

    index = feature_index(
        "previous_day_maximum"
    )

    np.testing.assert_allclose(
        features[:, index],
        history.max(),
        atol=1e-7
    )


# ==================================================
# 6. CYCLICAL TIME FEATURES
# ==================================================

def test_hour_features_at_midnight(features):

    sine = feature_index("hour_sin")

    cosine = feature_index("hour_cos")

    assert features[0, sine] == pytest.approx(
        0.0,
        abs=1e-6
    )

    assert features[0, cosine] == pytest.approx(
        1.0,
        abs=1e-6
    )


def test_hour_features_at_noon(features):

    sine = feature_index("hour_sin")

    cosine = feature_index("hour_cos")

    # Index 24 corresponds to 12:00 GMT.
    assert features[24, sine] == pytest.approx(
        0.0,
        abs=1e-6
    )

    assert features[24, cosine] == pytest.approx(
        -1.0,
        abs=1e-6
    )


@pytest.mark.parametrize(
    "name",
    [
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos"
    ]
)
def test_cyclical_feature_range(features, name):

    values = features[:, feature_index(name)]

    assert np.all(values >= -1.000001)

    assert np.all(values <= 1.000001)


def test_hour_cyclical_identity(features):

    sine = features[:, feature_index("hour_sin")]

    cosine = features[:, feature_index("hour_cos")]

    np.testing.assert_allclose(
        sine ** 2 + cosine ** 2,
        1.0,
        atol=1e-6
    )


def test_weekday_cyclical_identity(features):

    sine = features[:, feature_index("weekday_sin")]

    cosine = features[:, feature_index("weekday_cos")]

    np.testing.assert_allclose(
        sine ** 2 + cosine ** 2,
        1.0,
        atol=1e-6
    )


def test_weekday_features_for_monday(features):

    # 11 November 2013 was a Monday.
    sine = feature_index("weekday_sin")

    cosine = feature_index("weekday_cos")

    np.testing.assert_allclose(
        features[:, sine],
        0.0,
        atol=1e-6
    )

    np.testing.assert_allclose(
        features[:, cosine],
        1.0,
        atol=1e-6
    )


def test_different_weekday_features(history):

    monday = prep.create_features(
        history,
        np.array(
            ["2013-11-11"],
            dtype="datetime64[us]"
        )
    )

    tuesday = prep.create_features(
        history,
        np.array(
            ["2013-11-12"],
            dtype="datetime64[us]"
        )
    )

    index = feature_index("weekday_sin")

    assert not np.allclose(
        monday[:, index],
        tuesday[:, index]
    )


# ==================================================
# 7. INVALID HISTORICAL CONSUMPTION
# ==================================================

@pytest.mark.parametrize(
    "shape",
    [
        (1, 47),
        (1, 49),
        (48,)
    ]
)
def test_invalid_history_shape(
    shape,
    forecast_starts
):

    invalid_history = np.zeros(
        shape,
        dtype=np.float32
    )

    with pytest.raises(ValueError):

        prep.create_features(
            invalid_history,
            forecast_starts
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        -0.10,
        np.nan,
        np.inf,
        -np.inf
    ]
)
def test_invalid_history_values(
    history,
    forecast_starts,
    invalid_value
):

    history[0, 0] = invalid_value

    with pytest.raises(ValueError):

        prep.create_features(
            history,
            forecast_starts
        )


def test_invalid_forecast_timestamp(history):

    timestamps = np.array(
        ["NaT"],
        dtype="datetime64[us]"
    )

    with pytest.raises(ValueError):

        prep.create_features(
            history,
            timestamps
        )


def test_history_timestamp_count_mismatch(history):

    timestamps = np.array(
        ["2013-11-11", "2013-11-12"],
        dtype="datetime64[us]"
    )

    with pytest.raises(ValueError):

        prep.create_features(
            history,
            timestamps
        )


# ==================================================
# 8. ZERO CONSUMPTION AND INPUT PRESERVATION
# ==================================================

def test_zero_consumption_history(forecast_starts):

    history = np.zeros(
        (1, 48),
        dtype=np.float32
    )

    result = prep.create_features(
        history,
        forecast_starts
    )

    assert result.shape == (48, 10)

    assert np.isfinite(result).all()

    for name in [
        "previous_day_mean",
        "previous_day_std",
        "previous_day_maximum"
    ]:

        index = feature_index(name)

        assert np.all(result[:, index] == 0)


def test_original_history_not_modified(
    history,
    forecast_starts
):

    original = history.copy()

    prep.create_features(
        history,
        forecast_starts
    )

    np.testing.assert_array_equal(
        history,
        original
    )


def test_feature_generation_is_deterministic(
    history,
    forecast_starts
):

    first = prep.create_features(
        history,
        forecast_starts
    )

    second = prep.create_features(
        history,
        forecast_starts
    )

    np.testing.assert_array_equal(
        first,
        second
    )


# ==================================================
# 9. SYNTHETIC FORECASTING WINDOW FILE
# ==================================================

@pytest.fixture
def window_file(tmp_path, monkeypatch):

    monkeypatch.setattr(
        prep,
        "WINDOW_DIR",
        tmp_path
    )

    data = {
        "X": np.full(
            (2, 48),
            0.10,
            dtype=np.float32
        ),
        "y": np.full(
            (2, 48),
            0.20,
            dtype=np.float32
        ),
        "household_id": np.array([
            "TEST001",
            "TEST002"
        ]),
        "forecast_start": np.array(
            ["2013-11-11", "2013-11-12"],
            dtype="datetime64[us]"
        )
    }

    path = tmp_path / "train_windows.npz"

    np.savez(path, **data)

    return path, data


# ==================================================
# 10. FORECASTING WINDOW VALIDATION
# ==================================================

def test_load_valid_forecasting_windows(window_file):

    _, data = window_file

    X, y, households, timestamps = (
        prep.load_windows("train")
    )

    assert X.shape == (2, 48)

    assert y.shape == (2, 48)

    np.testing.assert_array_equal(X, data["X"])

    np.testing.assert_array_equal(y, data["y"])

    np.testing.assert_array_equal(
        households,
        data["household_id"]
    )

    np.testing.assert_array_equal(
        timestamps,
        data["forecast_start"]
    )


def test_load_missing_window_file(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        prep,
        "WINDOW_DIR",
        tmp_path
    )

    with pytest.raises(FileNotFoundError):

        prep.load_windows("train")


@pytest.mark.parametrize(
    "key",
    ["X", "y"]
)
@pytest.mark.parametrize(
    "invalid_value",
    [-0.1, np.nan, np.inf]
)
def test_invalid_window_consumption(
    window_file,
    key,
    invalid_value
):

    path, data = window_file

    data[key][0, 0] = invalid_value

    np.savez(path, **data)

    with pytest.raises(ValueError):

        prep.load_windows("train")


def test_window_target_shape_mismatch(window_file):

    path, data = window_file

    data["y"] = np.zeros(
        (2, 47),
        dtype=np.float32
    )

    np.savez(path, **data)

    with pytest.raises(ValueError):

        prep.load_windows("train")


def test_window_household_count_mismatch(window_file):

    path, data = window_file

    data["household_id"] = np.array([
        "TEST001"
    ])

    np.savez(path, **data)

    with pytest.raises(ValueError):

        prep.load_windows("train")


def test_window_timestamp_count_mismatch(window_file):

    path, data = window_file

    data["forecast_start"] = np.array(
        ["2013-11-11"],
        dtype="datetime64[us]"
    )

    np.savez(path, **data)

    with pytest.raises(ValueError):

        prep.load_windows("train")