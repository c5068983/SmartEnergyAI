import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from models.classification.predict_classification import load_windows, create_labels
from models.classification.train_classification import load_metadata, calculate_metrics

# Project paths and shared classification configuration.
ROOT_DIR = Path(__file__).resolve().parents[1]
WINDOW_DIR = ROOT_DIR / "data/splits/forecast_windows"
CLASSIFICATION_DIR = ROOT_DIR / "data/splits/classification"
REPORT_DIR = ROOT_DIR / "reports/comparison"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]
CLASS_LABELS = [0, 1, 2]
MODEL_COLOURS = ["#64748B", "#2563EB", "#16A34A", "#9333EA"]


def verify_alignment(data, household_ids, forecast_starts):
    """Ensure predictions correspond to the same households and timestamps."""
    if not np.array_equal(data["household_id"], household_ids):
        raise ValueError("Household alignment mismatch.")
    if not np.array_equal(data["forecast_start"], forecast_starts):
        raise ValueError("Forecast timestamp mismatch.")


def load_regression_predictions(filename, household_ids, forecast_starts, expected_shape):
    """Load and validate saved numerical consumption predictions."""
    with np.load(WINDOW_DIR / filename, allow_pickle=False) as data:
        verify_alignment(data, household_ids, forecast_starts)
        predictions = data["predictions"]
    if predictions.shape != expected_shape:
        raise ValueError(f"Incorrect prediction shape: {filename}")
    if not np.isfinite(predictions).all():
        raise ValueError(f"Invalid predictions: {filename}")
    if np.any(predictions < 0):
        raise ValueError(f"Negative predictions: {filename}")
    return predictions


def load_classification_predictions(household_ids, forecast_starts, actual_labels, baseline_labels):
    """Load Gradient Boosting predictions and verify common test labels."""
    path = CLASSIFICATION_DIR / "classification_test_predictions.npz"
    with np.load(path, allow_pickle=False) as data:
        verify_alignment(data, household_ids, forecast_starts)
        if not np.array_equal(data["actual_labels"], actual_labels):
            raise ValueError("Actual classification labels do not match.")
        if not np.array_equal(data["baseline_predictions"], baseline_labels):
            raise ValueError("Baseline classification labels do not match.")
        predictions = data["predictions"]
    if predictions.shape != actual_labels.shape:
        raise ValueError("Incorrect classification prediction shape.")
    if not np.isin(predictions, CLASS_LABELS).all():
        raise ValueError("Unexpected classification labels.")
    return predictions


def class_distribution(labels):
    """Count consumption intervals belonging to each category."""
    return {category: int(np.sum(labels == index)) for index, category in enumerate(CLASS_NAMES)}


def evaluate_model(name, actual, predicted):
    """Evaluate each approach using identical classification metrics."""
    actual = actual.reshape(-1)
    predicted = predicted.reshape(-1)
    metrics = calculate_metrics(actual, predicted)
    report = classification_report(
        actual, predicted, labels=CLASS_LABELS, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(actual, predicted, labels=CLASS_LABELS)
    metrics["high_class_recall"] = float(report["HIGH"]["recall"])
    print(f"\n{name.upper()}")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")
    print("\nConfusion matrix:")
    print(matrix)
    return {
        "metrics": {key: float(value) for key, value in metrics.items()},
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "predicted_class_distribution": class_distribution(predicted),
    }


def save_graph(fig, filename):
    """Save high-resolution comparison figures."""
    fig.tight_layout()
    fig.savefig(REPORT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Graph saved:", filename)


def plot_grouped_bars(categories, series, title, ylabel, filename, figsize=(12, 6), score_chart=True):
    """Shared bar-chart implementation for classification comparisons."""
    x = np.arange(len(categories))
    width = 0.8 / len(series)
    colours = MODEL_COLOURS if score_chart else ["#334155", *MODEL_COLOURS]
    fig, ax = plt.subplots(figsize=figsize)
    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=name, color=colours[index])
        if score_chart:
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        else:
            ax.bar_label(bars, padding=3, fontsize=8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if score_chart:
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.2)
    else:
        ax.margins(y=0.2)
    ax.legend()
    save_graph(fig, filename)


def plot_overall_comparison(results):
    """Compare overall classification performance across four approaches."""
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "high_class_recall"]
    names = ["Accuracy", "Macro\nPrecision", "Macro\nRecall", "Macro F1", "Weighted F1", "HIGH Recall"]
    series = {name: [result["metrics"][key] for key in keys] for name, result in results.items()}
    plot_grouped_bars(
        names,
        series,
        "Classification Performance Across Four Approaches",
        "Classification score",
        "classification_model_comparison.png",
        figsize=(15, 7),
    )


def plot_per_class_comparison(results):
    """Compare F1-score separately for LOW, MEDIUM and HIGH consumption."""
    series = {
        name: [result["classification_report"][category]["f1-score"] for category in CLASS_NAMES]
        for name, result in results.items()
    }
    plot_grouped_bars(
        CLASS_NAMES,
        series,
        "Per-Class F1 Performance Across Four Approaches",
        "F1-score",
        "classification_per_class_comparison.png",
    )


def plot_confusion_matrices(results):
    """Display normalised confusion matrices using a common colour scale."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (name, result) in zip(axes.flat, results.items()):
        matrix = np.asarray(result["confusion_matrix"], dtype=float)
        totals = matrix.sum(axis=1, keepdims=True)
        # Avoid division by zero when an actual class has no observations.
        normalised = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals != 0)
        display = ConfusionMatrixDisplay(confusion_matrix=normalised, display_labels=CLASS_NAMES)
        display.plot(ax=ax, cmap="Blues", values_format=".1%", colorbar=False, im_kw={"vmin": 0, "vmax": 1})
        ax.set_title(name)
    fig.suptitle("Normalised Confusion Matrix Comparison", fontsize=16)
    save_graph(fig, "classification_confusion_matrix_comparison.png")


def plot_class_distribution(results, actual_labels):
    """Compare actual and predicted consumption category distributions."""
    distributions = {"Actual": list(class_distribution(actual_labels).values())}
    distributions.update(
        {
            name: [result["predicted_class_distribution"][category] for category in CLASS_NAMES]
            for name, result in results.items()
        }
    )
    plot_grouped_bars(
        CLASS_NAMES,
        distributions,
        "Actual vs Predicted Consumption Class Distribution",
        "Number of half-hour intervals",
        "classification_distribution_comparison.png",
        figsize=(13, 7),
        score_chart=False,
    )


def write_csv(filename, fieldnames, rows):
    """Shared CSV writer for overall and per-class evaluation tables."""
    with open(REPORT_DIR / filename, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_results(results, metadata, actual_labels, household_ids):
    """Save comparison reports while preserving the frontend JSON contract."""
    baseline_f1 = results["Persistence"]["metrics"]["macro_f1"]
    rows = []
    # Calculate each model's relative macro F1 improvement over persistence.
    for name, result in results.items():
        metrics = result["metrics"]
        improvement = (metrics["macro_f1"] - baseline_f1) / baseline_f1 * 100 if baseline_f1 > 0 else None
        rows.append({"model": name, **metrics, "relative_macro_f1_improvement_percent": improvement})
    write_csv("classification_comparison.csv", list(rows[0].keys()), rows)
    # This report is consumed by the Django analytics API and React frontend.
    report = {
        "dataset_split": "test",
        "number_of_households": int(len(np.unique(household_ids))),
        "number_of_daily_windows": int(len(actual_labels)),
        "number_of_test_samples": int(actual_labels.size),
        "class_thresholds": {
            "lower_threshold_kwh": metadata["lower_threshold_kwh"],
            "upper_threshold_kwh": metadata["upper_threshold_kwh"],
        },
        "actual_class_distribution": class_distribution(actual_labels),
        "models": results,
        "summary": rows,
    }
    with open(REPORT_DIR / "classification_comparison.json", "w") as file:
        json.dump(report, file, indent=4)
    class_rows = [
        {"model": name, "class": category, **result["classification_report"][category]}
        for name, result in results.items()
        for category in CLASS_NAMES
    ]
    write_csv(
        "classification_per_class_comparison.csv",
        ["model", "class", "precision", "recall", "f1-score", "support"],
        class_rows,
    )
    print("\nComparison reports saved:", REPORT_DIR)


def compare_classifiers():
    print("SMARTENERGYAI CLASSIFICATION COMPARISON")
    metadata = load_metadata()
    lower = metadata["lower_threshold_kwh"]
    upper = metadata["upper_threshold_kwh"]
    X, y, household_ids, forecast_starts = load_windows("test")
    print("\nDATASET INFORMATION")
    print("Households:", len(np.unique(household_ids)))
    print("Daily windows:", len(X))
    print("Total intervals:", y.size)
    print(f"Lower threshold: {lower:.6f} kWh")
    print(f"Upper threshold: {upper:.6f} kWh")
    # Apply identical training-derived thresholds to all numerical forecasts.
    actual_labels = create_labels(y, lower, upper)
    baseline_labels = create_labels(X, lower, upper)
    approaches = {"Persistence": baseline_labels}
    # Convert Random Forest and CNN regression outputs into categories.
    for name, filename in [("Random Forest", "regression_test_predictions.npz"), ("CNN", "cnn_test_predictions.npz")]:
        predictions = load_regression_predictions(filename, household_ids, forecast_starts, y.shape)
        approaches[name] = create_labels(predictions, lower, upper)
    # Include the dedicated Gradient Boosting classifier.
    approaches["Gradient Boosting"] = load_classification_predictions(
        household_ids, forecast_starts, actual_labels, baseline_labels
    )
    print("\nAll prediction alignment checks PASSED.")
    results = {name: evaluate_model(name, actual_labels, predicted) for name, predicted in approaches.items()}
    print("\nFINAL CLASSIFICATION COMPARISON")
    print(f"{'Model':<22}{'Accuracy':<15}{'Macro F1':<15}{'Weighted F1':<15}{'HIGH Recall':<15}")
    for name, result in results.items():
        metrics = result["metrics"]
        print(
            f"{name:<22}{metrics['accuracy']:<15.6f}"
            f"{metrics['macro_f1']:<15.6f}"
            f"{metrics['weighted_f1']:<15.6f}"
            f"{metrics['high_class_recall']:<15.6f}"
        )
    highest_test_f1 = max(results, key=lambda name: results[name]["metrics"]["macro_f1"])
    print("\nHighest observed test macro F1:", highest_test_f1)
    # Save the evaluation results and generate coursework comparison figures.
    save_results(results, metadata, actual_labels, household_ids)
    plot_overall_comparison(results)
    plot_per_class_comparison(results)
    plot_confusion_matrices(results)
    plot_class_distribution(results, actual_labels)
    print("\nFour-model classification comparison completed.")


def evaluate_tariff_groups():
    from pathlib import Path
    import json
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score,
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
    )

    ROOT = Path(__file__).resolve().parents[1]
    WINDOWS = ROOT / "data/splits/forecast_windows"
    CLASSIFICATION = ROOT / "data/splits/classification"
    REPORTS = ROOT / "reports"
    REPORTS.mkdir(exist_ok=True)
    # Load test windows
    with np.load(WINDOWS / "test_windows.npz") as data:
        X = data["X"]
        y = data["y"]
        ids = data["household_id"]
        dates = data["forecast_start"]
    households = pd.read_csv(ROOT / "data/processed/selected_households.csv")
    tariff_map = households.set_index("household_id")["tariff_type"]
    tariffs = pd.Series(ids.astype(str)).map(tariff_map).to_numpy()
    assert not pd.isna(tariffs).any()
    groups = {
        "All Households": np.ones(len(ids), dtype=bool),
        "Standard": tariffs == "Std",
        "Time-of-Use": tariffs == "ToU",
    }
    # CNN evaluation
    with np.load(WINDOWS / "cnn_test_predictions.npz") as data:
        cnn_predictions = data["predictions"]
        assert np.array_equal(data["household_id"], ids)
        assert np.array_equal(data["forecast_start"], dates)
    assert cnn_predictions.shape == y.shape
    assert np.isfinite(cnn_predictions).all()
    cnn_results = []
    for name, mask in groups.items():
        actual = y[mask].ravel()
        predicted = cnn_predictions[mask].ravel()
        mae = mean_absolute_error(actual, predicted)
        baseline = mean_absolute_error(actual, X[mask].ravel())
        cnn_results.append(
            {
                "group": name,
                "households": len(np.unique(ids[mask])),
                "windows": int(mask.sum()),
                "MAE": mae,
                "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
                "R2": r2_score(actual, predicted),
                "baseline_MAE": baseline,
                "improvement_pct": ((baseline - mae) / baseline * 100),
            }
        )
    cnn_report = pd.DataFrame(cnn_results)
    print("\nCNN TARIFF EVALUATION")
    print(cnn_report.round(6).to_string(index=False))
    cnn_report.to_csv(REPORTS / "cnn_tariff_evaluation.csv", index=False)
    # Gradient Boosting evaluation
    with np.load(CLASSIFICATION / "test_classification.npz") as data:
        features = data["X"]
        labels = data["y"].ravel()
        assert np.array_equal(data["household_id"], ids)
        assert np.array_equal(data["forecast_start"], dates)
    assert len(labels) == len(ids) * 48
    assert len(features) == len(labels)
    bundle = joblib.load(ROOT / "models/classification/saved/best_gradient_boosting_classifier.joblib")
    estimators = [value for value in bundle.values() if hasattr(value, "predict") and hasattr(value, "classes_")]
    assert len(estimators) == 1
    classifier = estimators[0]
    predictions = classifier.predict(features)
    metadata = json.loads((CLASSIFICATION / "classification_metadata.json").read_text())
    baseline = np.searchsorted(
        [metadata["lower_threshold_kwh"], metadata["upper_threshold_kwh"]], X, side="right"
    ).ravel()
    results = []
    for name, mask in groups.items():
        interval_mask = np.repeat(mask, 48)
        actual = labels[interval_mask]
        predicted = predictions[interval_mask]
        results.append(
            {
                "group": name,
                "households": len(np.unique(ids[mask])),
                "samples": len(actual),
                "accuracy": accuracy_score(actual, predicted),
                "macro_precision": precision_score(
                    actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0
                ),
                "macro_recall": recall_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0),
                "macro_f1": f1_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0),
                "high_recall": recall_score(actual, predicted, labels=[2], average=None, zero_division=0)[0],
                "baseline_accuracy": accuracy_score(actual, baseline[interval_mask]),
            }
        )
    classification_report = pd.DataFrame(results)
    print("\nGRADIENT BOOSTING TARIFF EVALUATION")
    print(classification_report.round(6).to_string(index=False))
    classification_report.to_csv(REPORTS / "classification_tariff_evaluation.csv", index=False)
    print("\nTariff evaluation completed successfully.")


if __name__ == "__main__":
    compare_classifiers()
    evaluate_tariff_groups()
