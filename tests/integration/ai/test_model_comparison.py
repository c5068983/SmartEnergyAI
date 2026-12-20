import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    precision_recall_fscore_support
)


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

WINDOW_DIR = ROOT_DIR / "data/splits/forecast_windows"

CLASSIFICATION_DIR = (
    ROOT_DIR / "data/splits/classification"
)

REPORT_DIR = ROOT_DIR / "reports/comparison"

REGRESSION_MODELS = (
    "Baseline",
    "Random Forest",
    "CNN"
)

CLASSIFICATION_MODELS = (
    "Persistence",
    "Random Forest",
    "CNN",
    "Gradient Boosting"
)

CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]

CLASS_IDS = [0, 1, 2]


# ==================================================
# 2. LOAD ACTUAL EVALUATION ARTIFACTS
# ==================================================

def load_npz(path):

    assert path.exists(), (
        f"Missing evaluation artifact: {path}"
    )

    with np.load(path, allow_pickle=False) as data:

        return {
            key: data[key]
            for key in data.files
        }


@pytest.fixture(scope="module")
def test_windows():

    return load_npz(
        WINDOW_DIR / "test_windows.npz"
    )


@pytest.fixture(scope="module")
def regression_predictions(test_windows):

    return {

        "Baseline": test_windows["X"],

        "Random Forest": load_npz(
            WINDOW_DIR
            / "regression_test_predictions.npz"
        )["predictions"],

        "CNN": load_npz(
            WINDOW_DIR
            / "cnn_test_predictions.npz"
        )["predictions"]

    }


@pytest.fixture(scope="module")
def classification_artifact():

    return load_npz(
        CLASSIFICATION_DIR
        / "classification_test_predictions.npz"
    )


@pytest.fixture(scope="module")
def thresholds():

    path = (
        CLASSIFICATION_DIR
        / "classification_metadata.json"
    )

    with path.open(encoding="utf-8") as file:

        metadata = json.load(file)

    return [
        metadata["lower_threshold_kwh"],
        metadata["upper_threshold_kwh"]
    ]


@pytest.fixture(scope="module")
def actual_labels(test_windows, thresholds):

    return np.searchsorted(
        thresholds,
        test_windows["y"],
        side="right"
    ).astype(np.int8)


@pytest.fixture(scope="module")
def classification_predictions(
    regression_predictions,
    classification_artifact,
    thresholds
):

    return {

        "Persistence": np.searchsorted(
            thresholds,
            regression_predictions["Baseline"],
            side="right"
        ),

        "Random Forest": np.searchsorted(
            thresholds,
            regression_predictions["Random Forest"],
            side="right"
        ),

        "CNN": np.searchsorted(
            thresholds,
            regression_predictions["CNN"],
            side="right"
        ),

        "Gradient Boosting": (
            classification_artifact["predictions"]
        )

    }


# ==================================================
# 3. LOAD COMPARISON REPORTS
# ==================================================

@pytest.fixture(scope="module")
def regression_report():

    return pd.read_csv(
        REPORT_DIR / "overall_comparison.csv"
    )


@pytest.fixture(scope="module")
def daily_report():

    return pd.read_csv(
        REPORT_DIR
        / "daily_consumption_comparison.csv"
    )


@pytest.fixture(scope="module")
def bias_report():

    return pd.read_csv(
        REPORT_DIR / "prediction_bias.csv"
    )


@pytest.fixture(scope="module")
def classification_report():

    return pd.read_csv(
        REPORT_DIR / "classification_comparison.csv"
    )


@pytest.fixture(scope="module")
def per_class_report():

    return pd.read_csv(
        REPORT_DIR
        / "classification_per_class_comparison.csv"
    )


def get_model_row(report, model):

    rows = report.loc[
        report["model"] == model
    ]

    assert len(rows) == 1, (
        f"Expected exactly one report row for {model}"
    )

    return rows.iloc[0]


def assert_metric(actual, expected):

    assert float(actual) == pytest.approx(
        float(expected),
        rel=1e-5,
        abs=2e-6
    )


# ==================================================
# 4. PREDICTION ARTIFACT ALIGNMENT
# ==================================================

@pytest.mark.parametrize(
    "filename,directory",
    [
        (
            "regression_test_predictions.npz",
            WINDOW_DIR
        ),
        (
            "cnn_test_predictions.npz",
            WINDOW_DIR
        ),
        (
            "classification_test_predictions.npz",
            CLASSIFICATION_DIR
        )
    ]
)
def test_prediction_artifact_alignment(
    test_windows,
    filename,
    directory
):

    artifact = load_npz(
        directory / filename
    )

    assert artifact["predictions"].shape == (
        test_windows["y"].shape
    )

    np.testing.assert_array_equal(
        artifact["household_id"],
        test_windows["household_id"]
    )

    np.testing.assert_array_equal(
        artifact["forecast_start"],
        test_windows["forecast_start"]
    )


# ==================================================
# 5. INDEPENDENT REGRESSION METRICS
# ==================================================

def calculate_regression_metrics(
    actual,
    predicted
):

    actual = np.asarray(
        actual,
        dtype=np.float64
    ).reshape(-1)

    predicted = np.asarray(
        predicted,
        dtype=np.float64
    ).reshape(-1)

    assert actual.shape == predicted.shape

    errors = predicted - actual

    absolute_errors = np.abs(errors)

    squared_errors = errors ** 2

    mean_actual = actual.mean()

    absolute_denominator = np.abs(
        actual - mean_actual
    ).sum()

    squared_denominator = (
        (actual - mean_actual) ** 2
    ).sum()

    total_actual = np.abs(actual).sum()

    return {

        "mae": float(absolute_errors.mean()),

        "mse": float(squared_errors.mean()),

        "rmse": float(
            np.sqrt(squared_errors.mean())
        ),

        "r2": float(
            1 - squared_errors.sum()
            / squared_denominator
        ),

        "rae": float(
            absolute_errors.sum()
            / absolute_denominator
        ),

        "rrse": float(
            np.sqrt(
                squared_errors.sum()
                / squared_denominator
            )
        ),

        "wape": float(
            absolute_errors.sum()
            / total_actual * 100
        ),

        "median_absolute_error": float(
            np.median(absolute_errors)
        )

    }


@pytest.mark.parametrize(
    "model",
    REGRESSION_MODELS
)
def test_regression_metrics_match_report(
    test_windows,
    regression_predictions,
    regression_report,
    model
):

    actual = test_windows["y"]

    predicted = regression_predictions[model]

    calculated = calculate_regression_metrics(
        actual,
        predicted
    )

    reported = get_model_row(
        regression_report,
        model
    )

    for metric in ["mae", "rmse", "r2"]:

        assert_metric(
            reported[metric],
            calculated[metric]
        )


@pytest.mark.parametrize(
    "model",
    REGRESSION_MODELS
)
def test_mae_improvement_matches_report(
    test_windows,
    regression_predictions,
    regression_report,
    model
):

    actual = test_windows["y"]

    baseline = calculate_regression_metrics(
        actual,
        regression_predictions["Baseline"]
    )

    current = calculate_regression_metrics(
        actual,
        regression_predictions[model]
    )

    improvement = (
        (baseline["mae"] - current["mae"])
        / baseline["mae"] * 100
    )

    reported = get_model_row(
        regression_report,
        model
    )

    assert reported[
        "mae_improvement_percent"
    ] == pytest.approx(
        improvement,
        abs=1e-4
    )


# ==================================================
# 6. EXTENDED REGRESSION METRIC VERIFICATION
# ==================================================

@pytest.mark.parametrize(
    "model",
    REGRESSION_MODELS
)
def test_extended_regression_metrics(
    test_windows,
    regression_predictions,
    model
):

    actual = test_windows["y"].astype(
        np.float64
    ).reshape(-1)

    predicted = regression_predictions[
        model
    ].astype(
        np.float64
    ).reshape(-1)

    metrics = calculate_regression_metrics(
        actual,
        predicted
    )

    assert np.isfinite(
        list(metrics.values())
    ).all()

    assert metrics["mae"] >= 0

    assert metrics["mse"] >= 0

    assert metrics["rmse"] >= metrics["mae"]

    assert metrics["rae"] >= 0

    assert metrics["rrse"] >= 0

    assert metrics["wape"] >= 0

    assert metrics["r2"] <= 1

    # Cross-check the independently calculated
    # metrics against scikit-learn.

    assert_metric(
        metrics["mae"],
        mean_absolute_error(actual, predicted)
    )

    assert_metric(
        metrics["mse"],
        mean_squared_error(actual, predicted)
    )

    assert_metric(
        metrics["r2"],
        r2_score(actual, predicted)
    )

    # Verify mathematical relationships.

    assert_metric(
        metrics["rmse"] ** 2,
        metrics["mse"]
    )

    assert_metric(
        metrics["rrse"] ** 2,
        1 - metrics["r2"]
    )

    assert_metric(
        metrics["wape"],
        metrics["mae"] / actual.mean() * 100
    )


# ==================================================
# 7. DAILY CONSUMPTION METRICS
# ==================================================

@pytest.mark.parametrize(
    "model",
    REGRESSION_MODELS
)
def test_daily_consumption_metrics(
    test_windows,
    regression_predictions,
    daily_report,
    model
):

    actual_daily = test_windows["y"].sum(
        axis=1,
        dtype=np.float64
    )

    predicted_daily = regression_predictions[
        model
    ].sum(
        axis=1,
        dtype=np.float64
    )

    metrics = calculate_regression_metrics(
        actual_daily,
        predicted_daily
    )

    reported = get_model_row(
        daily_report,
        model
    )

    assert_metric(
        reported["daily_mae"],
        metrics["mae"]
    )

    assert_metric(
        reported["daily_rmse"],
        metrics["rmse"]
    )

    assert_metric(
        reported["daily_r2"],
        metrics["r2"]
    )

    assert_metric(
        reported["mean_actual_kwh"],
        actual_daily.mean()
    )

    assert_metric(
        reported["mean_predicted_kwh"],
        predicted_daily.mean()
    )

    assert_metric(
        reported["daily_bias"],
        (predicted_daily - actual_daily).mean()
    )


# ==================================================
# 8. PREDICTION BIAS
# ==================================================

@pytest.mark.parametrize(
    "model",
    REGRESSION_MODELS
)
def test_prediction_bias(
    test_windows,
    regression_predictions,
    bias_report,
    model
):

    actual = test_windows["y"].astype(
        np.float64
    )

    predicted = regression_predictions[
        model
    ].astype(np.float64)

    errors = predicted - actual

    actual_total = actual.sum()

    predicted_total = predicted.sum()

    aggregate_bias = (
        (predicted_total - actual_total)
        / actual_total * 100
    )

    reported = get_model_row(
        bias_report,
        model
    )

    assert_metric(
        reported["mean_bias_kwh"],
        errors.mean()
    )

    assert_metric(
        reported["total_actual_kwh"],
        actual_total
    )

    assert_metric(
        reported["total_predicted_kwh"],
        predicted_total
    )

    assert reported[
        "aggregate_bias_percent"
    ] == pytest.approx(
        aggregate_bias,
        abs=5e-5
    )


# ==================================================
# 9. CLASSIFICATION TARGET AND BASELINE ALIGNMENT
# ==================================================

def test_saved_actual_classification_labels(
    actual_labels,
    classification_artifact
):

    np.testing.assert_array_equal(

        classification_artifact["actual_labels"],

        actual_labels

    )


def test_saved_persistence_classification(
    classification_predictions,
    classification_artifact
):

    np.testing.assert_array_equal(

        classification_artifact[
            "baseline_predictions"
        ],

        classification_predictions["Persistence"]

    )


# ==================================================
# 10. INDEPENDENT CLASSIFICATION METRICS
# ==================================================

def calculate_classification_metrics(
    actual,
    predicted
):

    actual = np.asarray(
        actual
    ).reshape(-1).astype(np.int64)

    predicted = np.asarray(
        predicted
    ).reshape(-1).astype(np.int64)

    assert actual.shape == predicted.shape

    assert np.isin(actual, CLASS_IDS).all()

    assert np.isin(predicted, CLASS_IDS).all()

    matrix = np.zeros(
        (3, 3),
        dtype=np.int64
    )

    # Rows represent actual classes.
    # Columns represent predicted classes.

    np.add.at(
        matrix,
        (actual, predicted),
        1
    )

    true_positive = np.diag(matrix)

    support = matrix.sum(axis=1)

    predicted_count = matrix.sum(axis=0)

    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros(3, dtype=np.float64),
        where=predicted_count != 0
    )

    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(3, dtype=np.float64),
        where=support != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(3, dtype=np.float64),
        where=(precision + recall) != 0
    )

    return {

        "accuracy": float(
            true_positive.sum() / matrix.sum()
        ),

        "macro_precision": float(
            precision.mean()
        ),

        "macro_recall": float(
            recall.mean()
        ),

        "macro_f1": float(
            f1.mean()
        ),

        "weighted_f1": float(
            np.average(f1, weights=support)
        ),

        "high_class_recall": float(
            recall[2]
        ),

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "support": support,

        "confusion_matrix": matrix

    }


# ==================================================
# 11. CLASSIFICATION COMPARISON REPORT
# ==================================================

@pytest.mark.parametrize(
    "model",
    CLASSIFICATION_MODELS
)
def test_classification_metrics_match_report(
    actual_labels,
    classification_predictions,
    classification_report,
    model
):

    metrics = calculate_classification_metrics(
        actual_labels,
        classification_predictions[model]
    )

    reported = get_model_row(
        classification_report,
        model
    )

    for metric in [

        "accuracy",

        "macro_precision",

        "macro_recall",

        "macro_f1",

        "weighted_f1",

        "high_class_recall"

    ]:

        assert_metric(
            reported[metric],
            metrics[metric]
        )


# ==================================================
# 12. PER-CLASS CLASSIFICATION METRICS
# ==================================================

@pytest.mark.parametrize(
    "model",
    CLASSIFICATION_MODELS
)
def test_per_class_metrics_match_report(
    actual_labels,
    classification_predictions,
    per_class_report,
    model
):

    metrics = calculate_classification_metrics(
        actual_labels,
        classification_predictions[model]
    )

    rows = per_class_report.loc[
        per_class_report["model"] == model
    ]

    assert len(rows) == 3

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        matched = rows.loc[
            rows["class"] == class_name
        ]

        assert len(matched) == 1

        reported = matched.iloc[0]

        assert_metric(
            reported["precision"],
            metrics["precision"][index]
        )

        assert_metric(
            reported["recall"],
            metrics["recall"][index]
        )

        assert_metric(
            reported["f1-score"],
            metrics["f1"][index]
        )

        assert int(reported["support"]) == (
            metrics["support"][index]
        )


# ==================================================
# 13. CONFUSION MATRIX VERIFICATION
# ==================================================

@pytest.mark.parametrize(
    "model",
    CLASSIFICATION_MODELS
)
def test_confusion_matrix_consistency(
    actual_labels,
    classification_predictions,
    model
):

    actual = actual_labels.reshape(-1)

    predicted = classification_predictions[
        model
    ].reshape(-1)

    metrics = calculate_classification_metrics(
        actual,
        predicted
    )

    matrix = metrics["confusion_matrix"]

    expected = confusion_matrix(
        actual,
        predicted,
        labels=CLASS_IDS
    )

    assert matrix.shape == (3, 3)

    assert matrix.sum() == actual.size

    assert np.all(matrix >= 0)

    np.testing.assert_array_equal(
        matrix,
        expected
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=CLASS_IDS,
            zero_division=0
        )
    )

    np.testing.assert_allclose(
        metrics["precision"],
        precision
    )

    np.testing.assert_allclose(
        metrics["recall"],
        recall
    )

    np.testing.assert_allclose(
        metrics["f1"],
        f1
    )

    np.testing.assert_array_equal(
        metrics["support"],
        support
    )


# ==================================================
# 14. CLASSIFICATION IMPROVEMENT
# ==================================================

@pytest.mark.parametrize(
    "model",
    CLASSIFICATION_MODELS
)
def test_classification_improvement(
    actual_labels,
    classification_predictions,
    classification_report,
    model
):

    baseline = calculate_classification_metrics(
        actual_labels,
        classification_predictions["Persistence"]
    )

    current = calculate_classification_metrics(
        actual_labels,
        classification_predictions[model]
    )

    improvement = (
        (current["macro_f1"] - baseline["macro_f1"])
        / baseline["macro_f1"] * 100
    )

    reported = get_model_row(
        classification_report,
        model
    )

    assert reported[
        "relative_macro_f1_improvement_percent"
    ] == pytest.approx(
        improvement,
        abs=1e-4
    )


# ==================================================
# 15. CSV AND JSON REPORT CONSISTENCY
# ==================================================

def test_regression_csv_json_consistency():

    csv_report = pd.read_csv(
        REPORT_DIR / "overall_comparison.csv"
    )

    with (
        REPORT_DIR / "overall_comparison.json"
    ).open(encoding="utf-8") as file:

        json_report = pd.DataFrame(
            json.load(file)
        )

    assert set(csv_report["model"]) == (
        set(json_report["model"])
    )

    for model in REGRESSION_MODELS:

        csv_row = get_model_row(
            csv_report,
            model
        )

        json_row = get_model_row(
            json_report,
            model
        )

        for metric in [

            "mae",

            "rmse",

            "r2",

            "mae_improvement_percent"

        ]:

            assert_metric(
                csv_row[metric],
                json_row[metric]
            )