import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from services import forecasting_service


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

WINDOW_DIR = ROOT_DIR / "data/splits/forecast_windows"

CLASSIFICATION_DIR = (
    ROOT_DIR / "data/splits/classification"
)

WINDOW_SIZE = 48

rf = importlib.import_module(
    "models.regression.predict_regression"
)

cnn = importlib.import_module(
    "models.cnn.predict_cnn"
)

classifier = importlib.import_module(
    "models.classification.predict_classification"
)

PREDICTION_FILES = {
    "random_forest": (
        WINDOW_DIR / "regression_test_predictions.npz"
    ),
    "cnn": (
        WINDOW_DIR / "cnn_test_predictions.npz"
    ),
    "gradient_boosting": (
        CLASSIFICATION_DIR
        / "classification_test_predictions.npz"
    )
}

PREDICTORS = {
    "random_forest": rf.predict_consumption,
    "cnn": cnn.predict_consumption
}


# ==================================================
# 2. ACTUAL DATASET FIXTURES
# ==================================================

@pytest.fixture(scope="module")
def test_windows():

    path = WINDOW_DIR / "test_windows.npz"

    assert path.exists(), f"Missing dataset: {path}"

    with np.load(path, allow_pickle=False) as data:

        return {
            key: data[key]
            for key in [
                "X",
                "y",
                "household_id",
                "forecast_start"
            ]
        }


@pytest.fixture(scope="module")
def saved_predictions():

    results = {}

    for model, path in PREDICTION_FILES.items():

        assert path.exists(), (
            f"Missing predictions: {path}"
        )

        with np.load(path, allow_pickle=False) as data:

            results[model] = {
                key: data[key]
                for key in [
                    "predictions",
                    "household_id",
                    "forecast_start"
                ]
            }

    return results


@pytest.fixture(scope="module")
def classification_metadata():

    path = (
        CLASSIFICATION_DIR
        / "classification_metadata.json"
    )

    with path.open(encoding="utf-8") as file:

        return json.load(file)


@pytest.fixture(
    scope="module",
    params=[0, 0.25, 0.50, 0.75, 1.0],
    ids=[
        "first",
        "quarter",
        "middle",
        "three_quarters",
        "last"
    ]
)
def sample(request, test_windows):

    number_of_samples = len(test_windows["X"])

    assert number_of_samples > 0

    index = int(
        request.param * (number_of_samples - 1)
    )

    return {
        "index": index,

        "history": test_windows["X"][index].copy(),

        "actual": test_windows["y"][index].copy(),

        "household_id": str(
            test_windows["household_id"][index]
        ),

        "forecast_start": str(
            test_windows["forecast_start"][index]
        )
    }


# ==================================================
# 3. ACTUAL RANDOM FOREST MODEL
# ==================================================

def test_random_forest_model_loading():

    model = rf.load_model()

    assert model is not None

    assert callable(model.predict)

    assert model.n_features_in_ == 48

    assert model.n_outputs_ == 48

    assert len(model.estimators_) > 0


# ==================================================
# 4. ACTUAL CNN MODEL
# ==================================================

def test_cnn_model_loading():

    model, mean, std = cnn.load_model()

    assert model is not None

    assert np.isfinite(mean)

    assert np.isfinite(std)

    assert std > 0

    # The network must be in inference mode.
    assert model.training is False

    assert sum(
        parameter.numel()
        for parameter in model.parameters()
    ) > 0


def test_cnn_normalisation_uses_training_data():

    path = WINDOW_DIR / "train_windows.npz"

    with np.load(path, allow_pickle=False) as data:

        history = data["X"]

        expected_mean = float(history.mean())

        expected_std = float(history.std())

    _, mean, std = cnn.load_model()

    assert mean == pytest.approx(
        expected_mean,
        abs=1e-6
    )

    assert std == pytest.approx(
        expected_std,
        abs=1e-6
    )


# ==================================================
# 5. ACTUAL CLASSIFICATION MODEL
# ==================================================

def test_classifier_model_loading(
    classification_metadata
):

    bundle = classifier.load_model()

    model = bundle["model"]

    metadata = bundle["metadata"]

    assert model is not None

    assert callable(model.predict)

    assert callable(model.predict_proba)

    assert model.n_features_in_ == 10

    np.testing.assert_array_equal(
        model.classes_,
        [0, 1, 2]
    )

    assert metadata["class_names"] == [
        "LOW", "MEDIUM", "HIGH"
    ]

    assert metadata["feature_names"] == (
        classification_metadata["feature_names"]
    )

    for key in [
        "lower_threshold_kwh",
        "upper_threshold_kwh"
    ]:

        assert metadata[key] == pytest.approx(
            classification_metadata[key]
        )


# ==================================================
# 6. SAVED MODEL PREDICTION ALIGNMENT
# ==================================================

@pytest.mark.parametrize(
    "model",
    [
        "random_forest",
        "cnn",
        "gradient_boosting"
    ]
)
def test_saved_predictions_alignment(
    saved_predictions,
    test_windows,
    model
):

    result = saved_predictions[model]

    assert result["predictions"].shape == (
        test_windows["y"].shape
    )

    np.testing.assert_array_equal(
        result["household_id"],
        test_windows["household_id"]
    )

    np.testing.assert_array_equal(
        result["forecast_start"],
        test_windows["forecast_start"]
    )

    predictions = result["predictions"]

    assert np.isfinite(predictions).all()

    if model == "gradient_boosting":

        assert np.isin(
            predictions,
            [0, 1, 2]
        ).all()

    else:

        assert np.all(predictions >= 0)


# ==================================================
# 7. REAL FORECASTING MODEL INFERENCE
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["random_forest", "cnn"]
)
def test_forecast_matches_saved_predictions(
    sample,
    saved_predictions,
    model
):

    predictor = PREDICTORS[model]

    original = sample["history"].copy()

    predictions = predictor(sample["history"])

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    assert predictions.shape == (48,)

    assert np.isfinite(predictions).all()

    assert np.all(predictions >= 0)

    expected = saved_predictions[model][
        "predictions"
    ][sample["index"]]

    # Allow small differences caused by
    # floating-point arithmetic and batch inference.
    np.testing.assert_allclose(
        predictions,
        expected,
        rtol=1e-4,
        atol=2e-6
    )

    np.testing.assert_array_equal(
        sample["history"],
        original
    )


# ==================================================
# 8. REAL CLASSIFIER INFERENCE
# ==================================================

def test_classifier_matches_saved_predictions(
    sample,
    saved_predictions
):

    original = sample["history"].copy()

    result = classifier.predict_classification(
        sample["history"],
        sample["forecast_start"]
    )

    predictions = np.asarray(
        result["predictions"]
    )

    expected = saved_predictions[
        "gradient_boosting"
    ]["predictions"][sample["index"]]

    assert result["status"] == "success"

    assert result["number_of_predictions"] == 48

    assert predictions.shape == (48,)

    assert np.isin(
        predictions,
        [0, 1, 2]
    ).all()

    np.testing.assert_array_equal(
        predictions,
        expected
    )

    np.testing.assert_array_equal(
        sample["history"],
        original
    )


def test_real_classification_probabilities(sample):

    result = classifier.predict_classification(
        sample["history"],
        sample["forecast_start"]
    )

    assert len(result["intervals"]) == 48

    assert len(result["categories"]) == 48

    assert sum(
        result["class_distribution"].values()
    ) == 48

    class_names = ["LOW", "MEDIUM", "HIGH"]

    for index, interval in enumerate(
        result["intervals"]
    ):

        probabilities = interval["probabilities"]

        assert set(probabilities) == set(class_names)

        values = list(probabilities.values())

        assert np.isfinite(values).all()

        assert all(
            0 <= value <= 1
            for value in values
        )

        assert sum(values) == pytest.approx(
            1.0,
            abs=1e-6
        )

        category = interval["category"]

        class_id = interval["class_id"]

        assert class_names[class_id] == category

        assert result["categories"][index] == category

        assert interval["confidence"] == (
            pytest.approx(
                probabilities[category]
            )
        )

        assert probabilities[category] == (
            pytest.approx(max(values))
        )

        assert interval["interval"] == index

        assert interval["time"] == (
            f"{index // 2:02d}:"
            f"{index % 2 * 30:02d}"
        )


# ==================================================
# 9. PERSISTENCE BASELINE VERIFICATION
# ==================================================

def test_persistence_baseline(sample):

    result = forecasting_service.forecast_consumption(
        sample["history"],
        model="baseline"
    )

    predictions = result["forecasts"]["baseline"][
        "predictions"
    ]

    np.testing.assert_allclose(
        predictions,
        sample["history"],
        rtol=1e-6,
        atol=1e-7
    )

    summary = result["forecasts"]["baseline"][
        "summary"
    ]

    assert summary[
        "total_consumption_kwh"
    ] == pytest.approx(
        float(
            sample["history"].sum(dtype=np.float64)
        )
    )


# ==================================================
# 10. REAL MODEL REPRODUCIBILITY
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["random_forest", "cnn"]
)
def test_forecasting_inference_reproducibility(
    test_windows,
    model
):

    history = test_windows["X"][0]

    predictor = PREDICTORS[model]

    first = predictor(history)

    second = predictor(history)

    np.testing.assert_allclose(
        first,
        second,
        rtol=1e-6,
        atol=1e-7
    )


def test_classification_inference_reproducibility(
    test_windows
):

    history = test_windows["X"][0]

    start = str(
        test_windows["forecast_start"][0]
    )

    first = classifier.predict_classification(
        history,
        start
    )

    second = classifier.predict_classification(
        history,
        start
    )

    assert first == second


# ==================================================
# 11. ZERO CONSUMPTION BOUNDARY
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["random_forest", "cnn"]
)
def test_real_model_zero_consumption(model):

    history = np.zeros(
        48,
        dtype=np.float32
    )

    predictions = np.asarray(
        PREDICTORS[model](history)
    )

    assert predictions.shape == (48,)

    assert np.isfinite(predictions).all()

    assert np.all(predictions >= 0)

    # Zero previous-day consumption does not
    # necessarily imply zero future consumption.


def test_classifier_zero_consumption():

    history = np.zeros(
        48,
        dtype=np.float32
    )

    result = classifier.predict_classification(
        history,
        "2013-11-14T00:00:00"
    )

    assert len(result["predictions"]) == 48

    assert np.isin(
        result["predictions"],
        [0, 1, 2]
    ).all()

    assert sum(
        result["class_distribution"].values()
    ) == 48