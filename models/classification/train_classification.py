"""Gradient Boosting classification pipeline."""

import json
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import csv
import sys
import sklearn
from sklearn.metrics import classification_report, confusion_matrix, recall_score
import matplotlib
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from models.classification.predict_classification import load_windows, create_labels, create_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# PATH CONFIGURATION
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data/splits/classification"
MODEL_DIR = ROOT_DIR / "models/classification/saved"
REPORT_DIR = ROOT_DIR / "reports/classification"
MODEL_PATH = MODEL_DIR / "gradient_boosting_classifier.joblib"
RANDOM_STATE = 42
CLASS_LABELS = [0, 1, 2]
# MODEL CONFIGURATION
MODEL_PARAMETERS = {
    "learning_rate": 0.1,
    "max_iter": 100,
    "max_leaf_nodes": 31,
    "max_depth": None,
    "min_samples_leaf": 20,
    "l2_regularization": 0.1,
    "max_bins": 255,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
    "verbose": 1,
}


# LOAD CLASSIFICATION METADATA
def load_metadata():
    metadata_path = DATA_DIR / "classification_metadata.json"
    with open(metadata_path, "r") as file:
        return json.load(file)


# LOAD PREPARED DATASET
def load_dataset(split, number_of_features):
    file_path = DATA_DIR / f"{split}_classification.npz"
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    with np.load(file_path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int8)
    if X.ndim != 2:
        raise ValueError("Features must be two-dimensional.")
    if X.shape[1] != number_of_features:
        raise ValueError("Incorrect number of features.")
    if y.shape != (len(X),):
        raise ValueError("Feature and target shapes differ.")
    if len(X) == 0:
        raise ValueError("Dataset is empty.")
    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values detected.")
    if not np.isin(y, CLASS_LABELS).all():
        raise ValueError("Invalid classification labels.")
    return X, y


# CREATE GRADIENT BOOSTING MODEL
def create_model():
    return HistGradientBoostingClassifier(**MODEL_PARAMETERS)


# CALCULATE EVALUATION METRICS
def calculate_metrics(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(
            precision_score(actual, predicted, labels=CLASS_LABELS, average="macro", zero_division=0)
        ),
        "macro_recall": float(recall_score(actual, predicted, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(actual, predicted, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, predicted, labels=CLASS_LABELS, average="weighted", zero_division=0)),
    }


# TRAIN CLASSIFICATION MODEL
def train_model(X_train, y_train):
    model = create_model()
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time
    return model, training_time


# VALIDATION EVALUATION
def evaluate_validation(model, X_validation, y_validation, class_names):
    start_time = time.perf_counter()
    predictions = model.predict(X_validation)
    prediction_time = time.perf_counter() - start_time
    metrics = calculate_metrics(y_validation, predictions)
    for name, value in metrics.items():
        pass
    matrix = confusion_matrix(y_validation, predictions, labels=CLASS_LABELS)
    return (metrics, matrix, prediction_time)


# SAVE TRAINED MODEL
def save_model(model, metadata, metrics, training_time):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "model": model,
        "model_name": ("Histogram Gradient Boosting Classifier"),
        "model_type": "classification",
        "metadata": metadata,
        "parameters": MODEL_PARAMETERS,
        "validation_metrics": metrics,
        "training_time_seconds": training_time,
    }
    joblib.dump(model_bundle, MODEL_PATH, compress=3)


# SAVE VALIDATION RESULTS
def save_training_results(metrics, matrix, training_time, prediction_time, X_train, X_validation):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "model": ("Histogram Gradient Boosting Classifier"),
        "parameters": MODEL_PARAMETERS,
        "training_samples": len(X_train),
        "validation_samples": len(X_validation),
        "number_of_features": X_train.shape[1],
        "training_time_seconds": training_time,
        "validation_prediction_time_seconds": (prediction_time),
        "validation_metrics": metrics,
        "validation_confusion_matrix": (matrix.tolist()),
    }
    output_path = REPORT_DIR / "initial_validation_results.json"
    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)


# MAIN EXECUTION
def train_classifier():
    metadata = load_metadata()
    number_of_features = metadata["number_of_features"]
    class_names = metadata["class_names"]
    X_train, y_train = load_dataset("train", number_of_features)
    X_validation, y_validation = load_dataset("validation", number_of_features)
    if set(np.unique(y_train)) != set(CLASS_LABELS):
        raise ValueError("Training data must contain all three classes.")
    for name, value in MODEL_PARAMETERS.items():
        pass
    model, training_time = train_model(X_train, y_train)
    metrics, matrix, prediction_time = evaluate_validation(model, X_validation, y_validation, class_names)
    save_model(model, metadata, metrics, training_time)
    save_training_results(metrics, matrix, training_time, prediction_time, X_train, X_validation)


# Hyperparameter tuning
# OUTPUT CONFIGURATION
BEST_MODEL_PATH = MODEL_DIR / "best_gradient_boosting_classifier.joblib"
TUNING_CSV_PATH = REPORT_DIR / "tuning_results.csv"
TUNING_JSON_PATH = REPORT_DIR / "tuning_results.json"
# HYPERPARAMETER CONFIGURATIONS
CONFIGURATIONS = [
    {
        "name": "Model 1",
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
    },
    {
        "name": "Model 2",
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 0.5,
    },
    {
        "name": "Model 3",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 30,
        "l2_regularization": 0.5,
    },
    {
        "name": "Model 4",
        "learning_rate": 0.03,
        "max_iter": 400,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 50,
        "l2_regularization": 1.0,
    },
]


# TRAIN AND EVALUATE CONFIGURATION
def evaluate_configuration(configuration, X_train, y_train, X_validation, y_validation):
    model_name = configuration["name"]
    parameters = MODEL_PARAMETERS.copy()
    parameters.update({key: value for key, value in configuration.items() if key != "name"})
    parameters["verbose"] = 0
    for key, value in parameters.items():
        pass
    model = HistGradientBoostingClassifier(**parameters)
    # Train model
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time
    # Validation predictions
    start_time = time.perf_counter()
    predictions = model.predict(X_validation)
    prediction_time = time.perf_counter() - start_time
    # Overall evaluation metrics
    metrics = calculate_metrics(y_validation, predictions)
    # Recall for individual classes
    class_recall = recall_score(y_validation, predictions, labels=CLASS_LABELS, average=None, zero_division=0)
    matrix = confusion_matrix(y_validation, predictions, labels=CLASS_LABELS)
    result = {
        "model": model_name,
        "learning_rate": parameters["learning_rate"],
        "max_iter": parameters["max_iter"],
        "max_leaf_nodes": parameters["max_leaf_nodes"],
        "min_samples_leaf": parameters["min_samples_leaf"],
        "l2_regularization": parameters["l2_regularization"],
        **metrics,
        "low_recall": float(class_recall[0]),
        "medium_recall": float(class_recall[1]),
        "high_recall": float(class_recall[2]),
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
    }
    for key, value in metrics.items():
        pass
    return {"model": model, "parameters": parameters, "result": result, "confusion_matrix": matrix.tolist()}


# SAVE BEST MODEL
def save_best_model(best, metadata):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "model": best["model"],
        "model_name": ("Histogram Gradient Boosting Classifier"),
        "model_type": "classification",
        "selected_configuration": best["result"]["model"],
        "metadata": metadata,
        "parameters": best["parameters"],
        "validation_metrics": {
            key: best["result"][key]
            for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "high_recall"]
        },
        "training_time_seconds": (best["result"]["training_time_seconds"]),
        "selection_metric": "macro_f1",
        "python_version": sys.version,
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }
    joblib.dump(model_bundle, BEST_MODEL_PATH, compress=3)


# SAVE TUNING REPORTS
def save_tuning_results(results, best, confusion_matrices):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # Save CSV report
    with open(TUNING_CSV_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    # Save JSON report
    report = {
        "selection_metric": "macro_f1",
        "best_configuration": best["result"]["model"],
        "best_parameters": best["parameters"],
        "best_validation_metrics": best["result"],
        "all_configurations": results,
        "validation_confusion_matrices": (confusion_matrices),
        "python_version": sys.version,
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }
    with open(TUNING_JSON_PATH, "w") as file:
        json.dump(report, file, indent=4)


# DISPLAY MODEL COMPARISON
def print_comparison(results):
    for result in results:
        pass


# MAIN EXECUTION
def tune_classifier():
    metadata = load_metadata()
    number_of_features = metadata["number_of_features"]
    class_names = metadata["class_names"]
    X_train, y_train = load_dataset("train", number_of_features)
    X_validation, y_validation = load_dataset("validation", number_of_features)
    results = []
    confusion_matrices = {}
    best = None
    total_start = time.perf_counter()
    # Train and evaluate each configuration
    for configuration in CONFIGURATIONS:
        evaluation = evaluate_configuration(configuration, X_train, y_train, X_validation, y_validation)
        result = evaluation["result"]
        results.append(result)
        confusion_matrices[result["model"]] = evaluation["confusion_matrix"]
        # Select best model using validation macro F1
        if best is None or result["macro_f1"] > best["result"]["macro_f1"]:
            best = evaluation
    total_time = time.perf_counter() - total_start
    print_comparison(results)
    # Compare against initial configuration
    initial_f1 = results[0]["macro_f1"]
    best_f1 = best["result"]["macro_f1"]
    improvement = (best_f1 - initial_f1) / initial_f1 * 100 if initial_f1 > 0 else 0.0
    # Detailed report for selected configuration
    predictions = best["model"].predict(X_validation)
    save_best_model(best, metadata)
    save_tuning_results(results, best, confusion_matrices)


# Independent test-set evaluation
CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_best_model():
    """Load the selected classifier and verify library compatibility."""
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError("Run train_classification with the tune argument first.")
    # Load only trusted models generated by this project.
    bundle = joblib.load(BEST_MODEL_PATH)
    if bundle["scikit_learn_version"] != sklearn.__version__:
        raise ValueError("Scikit-learn version mismatch. Retrain in the current environment.")
    return bundle


def evaluate_predictions(actual, predicted):
    """Calculate overall metrics, per-class metrics and confusion matrix."""
    metrics = calculate_metrics(actual, predicted)
    report = classification_report(
        actual, predicted, labels=CLASS_LABELS, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(actual, predicted, labels=CLASS_LABELS)
    metrics["high_class_recall"] = float(report["HIGH"]["recall"])
    return metrics, report, matrix


def save_graph(fig, filename):
    """Save publication-quality evaluation figures."""
    fig.tight_layout()
    fig.savefig(REPORT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(matrix, filename, title, normalised=False):
    values = matrix.copy()
    # Normalise each row to show the proportion of actual class predictions.
    if normalised:
        totals = values.sum(axis=1, keepdims=True)
        values = np.divide(values, totals, out=np.zeros_like(values, dtype=float), where=totals != 0)
    fig, ax = plt.subplots(figsize=(8, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=values, display_labels=CLASS_NAMES)
    display.plot(ax=ax, cmap="Blues", values_format=".2%" if normalised else "d")
    ax.set_title(title)
    save_graph(fig, filename)


def plot_grouped_bars(categories, series, title, ylabel, filename, score_chart=True):
    """Shared plotting function for model and category comparisons."""
    x = np.arange(len(categories))
    width = 0.8 / len(series)
    colours = ["#2563EB", "#16A34A", "#F59E0B", "#64748B"]
    fig, ax = plt.subplots(figsize=(12, 6))
    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=name, color=colours[index % len(colours)])
        ax.bar_label(bars, fmt="%.4f" if score_chart else "%.0f", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if score_chart:
        ax.set_ylim(0, 1.1)
    else:
        ax.margins(y=0.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save_graph(fig, filename)


def generate_graphs(actual, predicted, metrics, report, matrix, baseline_metrics, baseline_matrix):
    """Generate the eight existing classification evaluation figures."""
    # Absolute, normalised and persistence baseline confusion matrices.
    matrix_charts = [
        (matrix, "confusion_matrix.png", "Gradient Boosting Confusion Matrix", False),
        (matrix, "confusion_matrix_normalised.png", "Normalised Classification Confusion Matrix", True),
        (baseline_matrix, "baseline_confusion_matrix.png", "Persistence Baseline Confusion Matrix", False),
    ]
    for values, filename, title, normalised in matrix_charts:
        plot_confusion_matrix(values, filename, title, normalised)
    # Compare precision, recall and F1-score across consumption categories.
    class_scores = {
        label: [report[name][key] for name in CLASS_NAMES]
        for label, key in [("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1-score")]
    }
    plot_grouped_bars(
        CLASS_NAMES, class_scores, "Classification Performance by Category", "Score", "class_performance.png"
    )
    # Compare actual and predicted class distributions.
    distribution = {
        name: [int(np.sum(values == label)) for label in CLASS_LABELS]
        for name, values in [("Actual", actual), ("Predicted", predicted)]
    }
    plot_grouped_bars(
        CLASS_NAMES,
        distribution,
        "Actual vs Predicted Consumption Categories",
        "Number of intervals",
        "class_distribution.png",
        False,
    )
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "high_class_recall"]
    metric_names = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "HIGH Recall"]
    plot_grouped_bars(
        metric_names,
        {
            "Persistence Baseline": [baseline_metrics[k] for k in metric_keys],
            "Gradient Boosting": [metrics[k] for k in metric_keys],
        },
        "Gradient Boosting vs Persistence Baseline",
        "Score",
        "baseline_comparison.png",
    )
    # Use validation results to compare hyperparameter configurations.
    with open(REPORT_DIR / "tuning_results.json", "r") as file:
        configurations = json.load(file)["all_configurations"]
    names = [row["model"] for row in configurations]
    plot_grouped_bars(
        names,
        {
            "Validation Accuracy": [r["accuracy"] for r in configurations],
            "Validation Macro F1": [r["macro_f1"] for r in configurations],
        },
        "Gradient Boosting Hyperparameter Comparison",
        "Score",
        "tuning_comparison.png",
    )
    plot_grouped_bars(
        names,
        {"Training time": [r["training_time_seconds"] for r in configurations]},
        "Training Time by Configuration",
        "Seconds",
        "training_time_comparison.png",
        False,
    )


def write_csv(filename, fieldnames, rows):
    """Write evaluation tables using a common CSV interface."""
    with open(REPORT_DIR / filename, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_evaluation_results(
    bundle,
    metrics,
    report,
    matrix,
    baseline_metrics,
    baseline_report,
    baseline_matrix,
    prediction_time,
    number_of_samples,
    number_of_households,
):
    """Preserve evaluation outputs for reporting and model comparisons."""
    results = {
        "model": bundle["model_name"],
        "selected_configuration": bundle["selected_configuration"],
        "model_parameters": bundle["parameters"],
        "dataset_split": "test",
        "number_of_test_samples": number_of_samples,
        "number_of_test_households": number_of_households,
        "classification_metadata": bundle["metadata"],
        "test_metrics": metrics,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "baseline_metrics": baseline_metrics,
        "baseline_classification_report": baseline_report,
        "baseline_confusion_matrix": baseline_matrix.tolist(),
        "prediction_time_seconds": prediction_time,
        "training_time_seconds": bundle["training_time_seconds"],
        "python_version": sys.version,
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }
    with open(REPORT_DIR / "test_results.json", "w") as file:
        json.dump(results, file, indent=4)
    write_csv(
        "test_metrics.csv",
        ["model", *metrics.keys()],
        [{"model": "Persistence Baseline", **baseline_metrics}, {"model": "Gradient Boosting", **metrics}],
    )
    class_rows = [
        {"model": model_name, "class": name, **class_report[name]}
        for model_name, class_report in [("Persistence Baseline", baseline_report), ("Gradient Boosting", report)]
        for name in CLASS_NAMES
    ]
    write_csv("per_class_metrics.csv", ["model", "class", "precision", "recall", "f1-score", "support"], class_rows)
    np.savetxt(REPORT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")


def validate_test_data(metadata, X_test, y_test):
    """Verify test labels, features, households and timestamp alignment."""
    history, actual_energy, household_ids, forecast_starts = load_windows("test")
    lower = metadata["lower_threshold_kwh"]
    upper = metadata["upper_threshold_kwh"]
    # Apply training-derived thresholds to the original test targets.
    actual_labels = create_labels(actual_energy, lower, upper).reshape(-1)
    if not np.array_equal(actual_labels, y_test):
        raise ValueError("Test labels are not correctly aligned.")
    expected_features = create_features(history, forecast_starts)
    if not np.array_equal(expected_features, X_test):
        raise ValueError("Test features are not correctly aligned.")
    del expected_features
    with np.load(DATA_DIR / "test_classification.npz", allow_pickle=False) as data:
        if not np.array_equal(household_ids, data["household_id"]):
            raise ValueError("Household alignment error.")
        if not np.array_equal(forecast_starts, data["forecast_start"]):
            raise ValueError("Timestamp alignment error.")
    return history, household_ids, forecast_starts


def evaluate_classifier():
    bundle = load_best_model()
    model = bundle["model"]
    metadata = bundle["metadata"]
    if metadata != load_metadata():
        raise ValueError("Dataset metadata does not match the trained model.")
    X_test, y_test = load_dataset("test", metadata["number_of_features"])
    history, household_ids, forecast_starts = validate_test_data(metadata, X_test, y_test)
    number_of_households = len(np.unique(household_ids))
    # Evaluate the trained classifier on unseen test data.
    start_time = time.perf_counter()
    predictions = model.predict(X_test)
    prediction_time = time.perf_counter() - start_time
    metrics, report, matrix = evaluate_predictions(y_test, predictions)
    # Persistence assumes consumption categories follow historical usage.
    baseline_predictions = create_labels(
        history, metadata["lower_threshold_kwh"], metadata["upper_threshold_kwh"]
    ).reshape(-1)
    baseline_metrics, baseline_report, baseline_matrix = evaluate_predictions(y_test, baseline_predictions)
    for name, value in metrics.items():
        pass
    for key in metrics:
        pass
    baseline_f1 = baseline_metrics["macro_f1"]
    if baseline_f1 > 0:
        improvement = (metrics["macro_f1"] - baseline_f1) / baseline_f1 * 100
    # Preserve aligned daily predictions for CNN and Random Forest comparisons.
    np.savez_compressed(
        DATA_DIR / "classification_test_predictions.npz",
        predictions=predictions.reshape(-1, 48),
        baseline_predictions=baseline_predictions.reshape(-1, 48),
        actual_labels=y_test.reshape(-1, 48),
        household_id=household_ids,
        forecast_start=forecast_starts,
    )
    save_evaluation_results(
        bundle,
        metrics,
        report,
        matrix,
        baseline_metrics,
        baseline_report,
        baseline_matrix,
        prediction_time,
        len(X_test),
        number_of_households,
    )
    generate_graphs(y_test, predictions, metrics, report, matrix, baseline_metrics, baseline_matrix)


def main():
    """Run the selected classification pipeline stage."""
    import argparse

    parser = argparse.ArgumentParser(description="SmartEnergyAI classification pipeline")
    parser.add_argument("stage", choices=["train", "tune", "evaluate", "all"], nargs="?", default="train")
    stage = parser.parse_args().stage
    if stage in ("train", "all"):
        train_classifier()
    if stage in ("tune", "all"):
        tune_classifier()
    if stage in ("evaluate", "all"):
        evaluate_classifier()


if __name__ == "__main__":
    main()
