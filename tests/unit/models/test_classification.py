import json
import importlib
from unittest.mock import Mock

import numpy as np
import pytest

from services import classification_service as service

from models.classification.prepare_classification import (
    FEATURE_NAMES,
    CLASS_NAMES
)


predictor = importlib.import_module(
    "models.classification.predict_classification"
)


# ==================================================
# 1. SYNTHETIC TEST FIXTURES
# ==================================================

@pytest.fixture
def history():

    return np.linspace(
        0.01,
        0.48,
        48,
        dtype=np.float32
    ).tolist()


@pytest.fixture
def forecast_start():

    return "2013-11-14T00:00:00"


@pytest.fixture
def mock_classifier(monkeypatch):

    def create(labels=None):

        if labels is None:

            labels = [0] * 16 + [1] * 12 + [2] * 20

        labels = np.asarray(
            labels,
            dtype=np.int8
        )

        probabilities = np.full(
            (48, 3),
            0.10,
            dtype=np.float64
        )

        probabilities[
            np.arange(48),
            labels
        ] = 0.80

        model = Mock()

        model.classes_ = np.array([0, 1, 2])

        model.n_features_in_ = 10

        model.predict.return_value = labels

        model.predict_proba.return_value = (
            probabilities
        )

        metadata = {

            "lower_threshold_kwh": 0.062,

            "upper_threshold_kwh": 0.142,

            "class_names": list(CLASS_NAMES),

            "feature_names": list(FEATURE_NAMES),

            "number_of_features": 10,

            "window_size": 48,

            "interval_minutes": 30,

            "time_zone": "GMT",

            "threshold_source": "training_targets",

            "threshold_quantiles": [
                1 / 3,
                2 / 3
            ]

        }

        bundle = {

            "model": model,

            "model_name": (
                "Histogram Gradient Boosting Classifier"
            ),

            "model_type": "classification",

            "selected_configuration": "Model 3",

            "metadata": metadata,

            "parameters": {},

            "validation_metrics": {},

            "selection_metric": "macro_f1"

        }

        monkeypatch.setattr(
            predictor,
            "load_model",
            lambda: bundle
        )

        return model

    return create


# ==================================================
# 2. INVALID CONSUMPTION HISTORY
# ==================================================

@pytest.mark.parametrize(
    "invalid_history",
    [
        [],
        [0.10] * 47,
        [0.10] * 49,
        [[0.10] * 48],
        [-0.10] + [0.10] * 47,
        [np.nan] + [0.10] * 47,
        [np.inf] + [0.10] * 47,
        [-np.inf] + [0.10] * 47
    ],
    ids=[
        "empty",
        "too_short",
        "too_long",
        "wrong_dimensions",
        "negative",
        "nan",
        "positive_infinity",
        "negative_infinity"
    ]
)
def test_invalid_classification_history(
    invalid_history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    with pytest.raises(ValueError):

        predictor.predict_classification(
            invalid_history,
            forecast_start
        )


# ==================================================
# 3. INVALID FORECAST DATES
# ==================================================

@pytest.mark.parametrize(
    "invalid_date",
    [
        "NaT",
        "invalid-date",
        "2013-11-14T12:00:00"
    ]
)
def test_invalid_forecast_start(
    history,
    invalid_date,
    mock_classifier
):

    mock_classifier()

    with pytest.raises(ValueError):

        predictor.predict_classification(
            history,
            invalid_date
        )


# ==================================================
# 4. CLASSIFICATION PREDICTION INTERFACE
# ==================================================

def test_classification_predictions(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = predictor.predict_classification(
        history,
        forecast_start
    )

    assert result["status"] == "success"

    assert result["model"] == "gradient_boosting"

    assert result["number_of_predictions"] == 48

    assert len(result["predictions"]) == 48

    assert len(result["categories"]) == 48

    assert len(result["intervals"]) == 48

    assert result["predictions"] == (
        [0] * 16 + [1] * 12 + [2] * 20
    )

    assert result["categories"] == (
        ["LOW"] * 16
        + ["MEDIUM"] * 12
        + ["HIGH"] * 20
    )


def test_classification_probabilities(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = predictor.predict_classification(
        history,
        forecast_start
    )

    for interval in result["intervals"]:

        probabilities = interval["probabilities"]

        assert set(probabilities) == {
            "LOW", "MEDIUM", "HIGH"
        }

        assert sum(
            probabilities.values()
        ) == pytest.approx(1.0)

        assert all(
            0 <= probability <= 1
            for probability in probabilities.values()
        )

        predicted_category = interval["category"]

        assert probabilities[
            predicted_category
        ] == pytest.approx(0.80)

        assert interval["confidence"] == (
            pytest.approx(0.80)
        )

        assert max(
            probabilities,
            key=probabilities.get
        ) == predicted_category


def test_classification_threshold_metadata(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = predictor.predict_classification(
        history,
        forecast_start
    )

    thresholds = result["class_thresholds"]

    assert thresholds[
        "lower_threshold_kwh"
    ] == pytest.approx(0.062)

    assert thresholds[
        "upper_threshold_kwh"
    ] == pytest.approx(0.142)


def test_classifier_feature_input(
    history,
    forecast_start,
    mock_classifier
):

    model = mock_classifier()

    predictor.predict_classification(
        history,
        forecast_start
    )

    model.predict.assert_called_once()

    model.predict_proba.assert_called_once()

    features = model.predict.call_args.args[0]

    probability_features = (
        model.predict_proba.call_args.args[0]
    )

    assert features.shape == (48, 10)

    assert np.isfinite(features).all()

    np.testing.assert_array_equal(
        features,
        probability_features
    )

    same_interval_index = list(
        FEATURE_NAMES
    ).index(
        "previous_day_same_interval"
    )

    np.testing.assert_allclose(
        features[:, same_interval_index],
        history
    )


def test_classification_interval_alignment(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = predictor.predict_classification(
        history,
        forecast_start
    )

    assert result["forecast_horizon_hours"] == 24

    assert result["interval_minutes"] == 30

    assert result["time_zone"] == "GMT"

    for index, interval in enumerate(
        result["intervals"]
    ):

        expected_time = (
            f"{index // 2:02d}:"
            f"{index % 2 * 30:02d}"
        )

        assert interval["interval"] == index

        assert interval["time"] == expected_time

        assert interval["category"] == (
            result["categories"][index]
        )

        assert interval["class_id"] == (
            result["predictions"][index]
        )


def test_classification_deterministic(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    first = predictor.predict_classification(
        history,
        forecast_start
    )

    second = predictor.predict_classification(
        history,
        forecast_start
    )

    assert first == second


def test_classification_prediction_json(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = predictor.predict_classification(
        history,
        forecast_start
    )

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


# ==================================================
# 5. CLASSIFICATION SERVICE SUMMARIES
# ==================================================

def test_classification_distribution(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = service.classify_consumption(
        history,
        forecast_start
    )

    assert result["class_distribution"] == {

        "LOW": 16,

        "MEDIUM": 12,

        "HIGH": 20

    }

    summary = result["summary"]

    assert summary["low_consumption_intervals"] == 16

    assert summary["medium_consumption_intervals"] == 12

    assert summary["high_consumption_intervals"] == 20

    percentages = summary[
        "class_distribution_percent"
    ]

    assert percentages["LOW"] == pytest.approx(
        16 / 48 * 100,
        abs=0.01
    )

    assert percentages["MEDIUM"] == pytest.approx(
        12 / 48 * 100,
        abs=0.01
    )

    assert percentages["HIGH"] == pytest.approx(
        20 / 48 * 100,
        abs=0.01
    )

    assert sum(
        percentages.values()
    ) == pytest.approx(
        100.0,
        abs=0.02
    )


def test_average_predicted_class_probability(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = service.classify_consumption(
        history,
        forecast_start
    )

    assert result["summary"][
        "average_predicted_class_probability"
    ] == pytest.approx(0.80)


def test_dominant_category_and_high_intervals(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = service.classify_consumption(
        history,
        forecast_start
    )

    summary = result["summary"]

    assert summary["dominant_category"] == "HIGH"

    assert summary["high_consumption_expected"] is True

    expected_times = [

        f"{i // 2:02d}:{i % 2 * 30:02d}"

        for i in range(28, 48)

    ]

    assert summary["high_consumption_times"] == (
        expected_times
    )


def test_no_high_consumption(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier(
        labels=[0] * 48
    )

    result = service.classify_consumption(
        history,
        forecast_start
    )

    summary = result["summary"]

    assert summary["dominant_category"] == "LOW"

    assert summary["high_consumption_intervals"] == 0

    assert summary["high_consumption_expected"] is False

    assert summary["high_consumption_times"] == []


# ==================================================
# 6. HOUSEHOLD CLASSIFICATION INTERFACE
# ==================================================

@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_classify_household(
    history,
    forecast_start,
    mock_classifier,
    monkeypatch,
    split
):

    mock_classifier()

    def mock_history(
        household_id,
        forecast_date,
        split="test"
    ):

        return {

            "household_id": household_id,

            "forecast_date": forecast_date,

            "forecast_start": forecast_start,

            "dataset_split": split,

            "number_of_readings": 48,

            "history": history.copy(),

            "previous_day_consumption_kwh": (
                float(sum(history))
            )

        }

    monkeypatch.setattr(
        service,
        "get_household_history",
        mock_history
    )

    result = service.classify_household(
        "TEST001",
        "2013-11-14",
        split=split
    )

    assert result["household_id"] == "TEST001"

    assert result["forecast_date"] == "2013-11-14"

    assert result["dataset_split"] == split

    assert result["number_of_predictions"] == 48

    assert result[
        "previous_day_consumption_kwh"
    ] == pytest.approx(sum(history))


# ==================================================
# 7. CLASSIFICATION SERVICE JSON COMPATIBILITY
# ==================================================

def test_classification_service_json(
    history,
    forecast_start,
    mock_classifier
):

    mock_classifier()

    result = service.classify_consumption(
        history,
        forecast_start
    )

    assert result["classification_note"]

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result