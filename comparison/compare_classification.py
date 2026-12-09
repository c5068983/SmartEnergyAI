import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from models.classification.prepare_classification import (
    load_windows,
    create_labels
)

from models.classification.train_classification import (
    load_metadata,
    calculate_metrics
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

WINDOW_DIR = (
    ROOT_DIR / "data/splits/forecast_windows"
)

CLASSIFICATION_DIR = (
    ROOT_DIR / "data/splits/classification"
)

REPORT_DIR = ROOT_DIR / "reports/comparison"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]

CLASS_LABELS = [0, 1, 2]

MODEL_COLOURS = [
    "#64748B",
    "#2563EB",
    "#16A34A",
    "#9333EA"
]


# ==================================================
# 2. VERIFY PREDICTION ALIGNMENT
# ==================================================

def verify_alignment(data, household_ids, forecast_starts):

    if not np.array_equal(
        data["household_id"],
        household_ids
    ):
        raise ValueError("Household alignment mismatch.")

    if not np.array_equal(
        data["forecast_start"],
        forecast_starts
    ):
        raise ValueError("Forecast timestamp mismatch.")


# ==================================================
# 3. LOAD REGRESSION PREDICTIONS
# ==================================================

def load_regression_predictions(
    filename,
    household_ids,
    forecast_starts,
    expected_shape
):

    path = WINDOW_DIR / filename

    with np.load(path, allow_pickle=False) as data:

        verify_alignment(
            data,
            household_ids,
            forecast_starts
        )

        predictions = data["predictions"]

    if predictions.shape != expected_shape:
        raise ValueError(
            f"Incorrect prediction shape: {filename}"
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            f"Invalid predictions: {filename}"
        )

    if np.any(predictions < 0):
        raise ValueError(
            f"Negative predictions: {filename}"
        )

    return predictions


# ==================================================
# 4. LOAD GRADIENT BOOSTING CLASSIFICATIONS
# ==================================================

def load_classification_predictions(
    household_ids,
    forecast_starts,
    actual_labels,
    baseline_labels
):

    path = (
        CLASSIFICATION_DIR
        / "classification_test_predictions.npz"
    )

    with np.load(path, allow_pickle=False) as data:

        verify_alignment(
            data,
            household_ids,
            forecast_starts
        )

        if not np.array_equal(
            data["actual_labels"],
            actual_labels
        ):
            raise ValueError(
                "Actual classification labels do not match."
            )

        if not np.array_equal(
            data["baseline_predictions"],
            baseline_labels
        ):
            raise ValueError(
                "Baseline classification labels do not match."
            )

        predictions = data["predictions"]

    if predictions.shape != actual_labels.shape:
        raise ValueError(
            "Incorrect classification prediction shape."
        )

    if not np.isin(predictions, CLASS_LABELS).all():
        raise ValueError(
            "Unexpected classification labels."
        )

    return predictions


# ==================================================
# 5. EVALUATE INDIVIDUAL APPROACH
# ==================================================

def evaluate_model(name, actual, predicted):

    actual = actual.reshape(-1)

    predicted = predicted.reshape(-1)

    metrics = calculate_metrics(
        actual,
        predicted
    )

    report = classification_report(
        actual,
        predicted,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=CLASS_LABELS
    )

    metrics["high_class_recall"] = float(
        report["HIGH"]["recall"]
    )

    distribution = {
        category: int(np.sum(predicted == index))
        for index, category in enumerate(CLASS_NAMES)
    }

    print(f"\n{name.upper()}")

    print("-" * 70)

    for key, value in metrics.items():

        print(f"{key}: {value:.6f}")

    print("\nConfusion matrix:")

    print(matrix)

    return {
        "metrics": {
            key: float(value)
            for key, value in metrics.items()
        },
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "predicted_class_distribution": distribution
    }


# ==================================================
# 6. SAVE GRAPH
# ==================================================

def save_graph(fig, filename):

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Graph saved:", filename)


# ==================================================
# 7. OVERALL CLASSIFICATION COMPARISON
# ==================================================

def plot_overall_comparison(results):

    metric_keys = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "high_class_recall"
    ]

    metric_names = [
        "Accuracy",
        "Macro\nPrecision",
        "Macro\nRecall",
        "Macro F1",
        "Weighted F1",
        "HIGH Recall"
    ]

    x = np.arange(len(metric_keys))

    width = 0.2

    fig, ax = plt.subplots(figsize=(15, 7))

    for index, (name, result) in enumerate(
        results.items()
    ):

        values = [
            result["metrics"][key]
            for key in metric_keys
        ]

        offset = (index - 1.5) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=name,
            color=MODEL_COLOURS[index]
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=8
        )

    ax.set_xticks(x)

    ax.set_xticklabels(metric_names)

    ax.set_ylim(0, 1.1)

    ax.set_ylabel("Classification score")

    ax.set_title(
        "Classification Performance Across Four Approaches"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.2)

    save_graph(
        fig,
        "classification_model_comparison.png"
    )


# ==================================================
# 8. PER-CLASS F1 COMPARISON
# ==================================================

def plot_per_class_comparison(results):

    x = np.arange(len(CLASS_NAMES))

    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, (name, result) in enumerate(
        results.items()
    ):

        report = result["classification_report"]

        values = [
            report[category]["f1-score"]
            for category in CLASS_NAMES
        ]

        bars = ax.bar(
            x + (index - 1.5) * width,
            values,
            width,
            label=name,
            color=MODEL_COLOURS[index]
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(x)

    ax.set_xticklabels(CLASS_NAMES)

    ax.set_ylim(0, 1.1)

    ax.set_ylabel("F1-score")

    ax.set_title(
        "Per-Class F1 Performance Across Four Approaches"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.2)

    save_graph(
        fig,
        "classification_per_class_comparison.png"
    )


# ==================================================
# 9. CONFUSION MATRIX COMPARISON
# ==================================================

def plot_confusion_matrices(results):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10)
    )

    for ax, (name, result) in zip(
        axes.flat,
        results.items()
    ):

        matrix = np.asarray(
            result["confusion_matrix"],
            dtype=float
        )

        totals = matrix.sum(
            axis=1,
            keepdims=True
        )

        normalised = np.divide(
            matrix,
            totals,
            out=np.zeros_like(matrix),
            where=totals != 0
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=normalised,
            display_labels=CLASS_NAMES
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            values_format=".1%",
            colorbar=False,
            im_kw={"vmin": 0, "vmax": 1}
        )

        ax.set_title(name)

    fig.suptitle(
        "Normalised Confusion Matrix Comparison",
        fontsize=16
    )

    save_graph(
        fig,
        "classification_confusion_matrix_comparison.png"
    )


# ==================================================
# 10. ACTUAL VS PREDICTED CLASS DISTRIBUTION
# ==================================================

def plot_class_distribution(results, actual_labels):

    actual_counts = [
        int(np.sum(actual_labels == index))
        for index in CLASS_LABELS
    ]

    distributions = {
        "Actual": actual_counts
    }

    for name, result in results.items():

        distributions[name] = [
            result["predicted_class_distribution"][category]
            for category in CLASS_NAMES
        ]

    x = np.arange(len(CLASS_NAMES))

    width = 0.16

    fig, ax = plt.subplots(figsize=(13, 7))

    colours = ["#334155", *MODEL_COLOURS]

    for index, (name, values) in enumerate(
        distributions.items()
    ):

        bars = ax.bar(
            x + (index - 2) * width,
            values,
            width,
            label=name,
            color=colours[index]
        )

        ax.bar_label(
            bars,
            padding=3,
            fontsize=8,
            rotation=90
        )

    ax.set_xticks(x)

    ax.set_xticklabels(CLASS_NAMES)

    ax.set_ylabel("Number of half-hour intervals")

    ax.set_title(
        "Actual vs Predicted Consumption Class Distribution"
    )

    ax.margins(y=0.2)

    ax.legend()

    save_graph(
        fig,
        "classification_distribution_comparison.png"
    )


# ==================================================
# 11. SAVE RESULTS
# ==================================================

def save_results(
    results,
    metadata,
    actual_labels,
    household_ids
):

    baseline_f1 = results[
        "Persistence"
    ]["metrics"]["macro_f1"]

    rows = []

    for name, result in results.items():

        metrics = result["metrics"]

        improvement = (
            (metrics["macro_f1"] - baseline_f1)
            / baseline_f1 * 100
            if baseline_f1 > 0
            else None
        )

        rows.append({
            "model": name,
            **metrics,
            "relative_macro_f1_improvement_percent": improvement
        })

    # Overall CSV
    with open(
        REPORT_DIR / "classification_comparison.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)

    # Detailed JSON for Django and React
    report = {
        "dataset_split": "test",
        "number_of_households": int(
            len(np.unique(household_ids))
        ),
        "number_of_daily_windows": int(
            len(actual_labels)
        ),
        "number_of_test_samples": int(
            actual_labels.size
        ),
        "class_thresholds": {
            "lower_threshold_kwh": metadata[
                "lower_threshold_kwh"
            ],
            "upper_threshold_kwh": metadata[
                "upper_threshold_kwh"
            ]
        },
        "actual_class_distribution": {
            category: int(
                np.sum(actual_labels == index)
            )
            for index, category in enumerate(CLASS_NAMES)
        },
        "models": results,
        "summary": rows
    }

    with open(
        REPORT_DIR / "classification_comparison.json",
        "w"
    ) as file:

        json.dump(report, file, indent=4)

    # Individual category metrics
    with open(
        REPORT_DIR / "classification_per_class_comparison.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "class",
                "precision",
                "recall",
                "f1-score",
                "support"
            ]
        )

        writer.writeheader()

        for name, result in results.items():

            for category in CLASS_NAMES:

                writer.writerow({
                    "model": name,
                    "class": category,
                    **result["classification_report"][category]
                })

    print("\nComparison reports saved:", REPORT_DIR)


# ==================================================
# 12. MAIN EXECUTION
# ==================================================

def main():

    print("SMARTENERGYAI CLASSIFICATION COMPARISON")

    print("=" * 75)

    metadata = load_metadata()

    lower = metadata["lower_threshold_kwh"]

    upper = metadata["upper_threshold_kwh"]

    X, y, household_ids, forecast_starts = (
        load_windows("test")
    )

    print("\nDATASET INFORMATION")

    print("-" * 75)

    print("Households:", len(np.unique(household_ids)))

    print("Daily windows:", len(X))

    print("Total intervals:", y.size)

    print(f"Lower threshold: {lower:.6f} kWh")

    print(f"Upper threshold: {upper:.6f} kWh")

    # Convert actual consumption into common labels
    actual_labels = create_labels(
        y,
        lower,
        upper
    )

    # Persistence baseline
    baseline_labels = create_labels(
        X,
        lower,
        upper
    )

    # Random Forest regression predictions
    rf_predictions = load_regression_predictions(
        "regression_test_predictions.npz",
        household_ids,
        forecast_starts,
        y.shape
    )

    rf_labels = create_labels(
        rf_predictions,
        lower,
        upper
    )

    # CNN regression predictions
    cnn_predictions = load_regression_predictions(
        "cnn_test_predictions.npz",
        household_ids,
        forecast_starts,
        y.shape
    )

    cnn_labels = create_labels(
        cnn_predictions,
        lower,
        upper
    )

    # Dedicated Gradient Boosting classifier
    gbc_labels = load_classification_predictions(
        household_ids,
        forecast_starts,
        actual_labels,
        baseline_labels
    )

    print("\nAll prediction alignment checks PASSED.")

    approaches = {
        "Persistence": baseline_labels,
        "Random Forest": rf_labels,
        "CNN": cnn_labels,
        "Gradient Boosting": gbc_labels
    }

    results = {}

    for name, predicted_labels in approaches.items():

        results[name] = evaluate_model(
            name,
            actual_labels,
            predicted_labels
        )

    print("\nFINAL CLASSIFICATION COMPARISON")

    print("=" * 90)

    print(
        f"{'Model':<22}"
        f"{'Accuracy':<15}"
        f"{'Macro F1':<15}"
        f"{'Weighted F1':<15}"
        f"{'HIGH Recall':<15}"
    )

    print("-" * 90)

    for name, result in results.items():

        metrics = result["metrics"]

        print(
            f"{name:<22}"
            f"{metrics['accuracy']:<15.6f}"
            f"{metrics['macro_f1']:<15.6f}"
            f"{metrics['weighted_f1']:<15.6f}"
            f"{metrics['high_class_recall']:<15.6f}"
        )

    highest_test_f1 = max(
        results,
        key=lambda name: results[name]["metrics"]["macro_f1"]
    )

    print(
        "\nHighest observed test macro F1:",
        highest_test_f1
    )

    save_results(
        results,
        metadata,
        actual_labels,
        household_ids
    )

    print("\nGENERATING COMPARISON GRAPHS")

    print("=" * 75)

    plot_overall_comparison(results)

    plot_per_class_comparison(results)

    plot_confusion_matrices(results)

    plot_class_distribution(
        results,
        actual_labels
    )

    print("\nFour-model classification comparison completed.")


if __name__ == "__main__":

    main()