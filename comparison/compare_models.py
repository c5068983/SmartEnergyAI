from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
REPORT_DIR = BASE_DIR / "reports/comparison"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load actual testing data
with np.load(DATA_DIR / "test_windows.npz") as data:

    X_test = data["X"]
    y_test = data["y"]
    household_ids = data["household_id"]
    forecast_starts = data["forecast_start"]


# Load and verify model predictions
def load_predictions(filename):

    with np.load(DATA_DIR / filename) as data:

        predictions = data["predictions"]

        np.testing.assert_array_equal(
            data["household_id"],
            household_ids
        )

        np.testing.assert_array_equal(
            data["forecast_start"],
            forecast_starts
        )

    if predictions.shape != y_test.shape:

        raise ValueError(
            f"Incorrect prediction shape: {filename}"
        )

    if not np.isfinite(predictions).all():

        raise ValueError(
            f"Invalid predictions: {filename}"
        )

    return predictions


cnn_predictions = load_predictions(
    "cnn_test_predictions.npz"
)

rf_predictions = load_predictions(
    "regression_test_predictions.npz"
)

baseline_predictions = X_test.copy()

models = {
    "Baseline": baseline_predictions,
    "Random Forest": rf_predictions,
    "CNN": cnn_predictions
}

print("SMARTENERGYAI MODEL COMPARISON")
print("=" * 70)

print("Households:", len(np.unique(household_ids)))
print("Testing samples:", len(y_test))
print("Total predictions per model:", y_test.size)
print("Household and timestamp alignment: PASSED")


# Calculate evaluation metrics
def evaluate_model(name, predicted):

    return {
        "model": name,

        "mae": mean_absolute_error(
            y_test.ravel(),
            predicted.ravel()
        ),

        "rmse": np.sqrt(
            mean_squared_error(
                y_test.ravel(),
                predicted.ravel()
            )
        ),

        "r2": r2_score(
            y_test.ravel(),
            predicted.ravel()
        )
    }


results = pd.DataFrame([
    evaluate_model(name, predictions)
    for name, predictions in models.items()
])

baseline_mae = results.loc[
    results["model"] == "Baseline", "mae"
].iloc[0]

results["mae_improvement_percent"] = (
    (baseline_mae - results["mae"])
    / baseline_mae * 100
)

print("\nOVERALL TEST PERFORMANCE")
print("=" * 70)

print(results.to_string(index=False))

# Save comparison metrics
results.to_csv(
    REPORT_DIR / "overall_comparison.csv",
    index=False
)

# Export metrics for future web integration
results.to_json(
    REPORT_DIR / "overall_comparison.json",
    orient="records",
    indent=4
)

# Identify best observed test metrics
print("\nPERFORMANCE SUMMARY")
print("=" * 70)

print(
    "Lowest MAE:",
    results.loc[results["mae"].idxmin(), "model"]
)

print(
    "Lowest RMSE:",
    results.loc[results["rmse"].idxmin(), "model"]
)

print(
    "Highest R2:",
    results.loc[results["r2"].idxmax(), "model"]
)

print("Default forecasting model: CNN")
print("Selection criterion: Validation MAE")


# Graphs
colours = ["#94a3b8", "#2563eb", "#16a34a"]

for metric in ["mae", "rmse", "r2"]:

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        results["model"],
        results[metric],
        color=colours,
        width=0.55
    )

    plt.bar_label(
        bars,
        fmt="%.6f",
        padding=5
    )

    plt.title(
        f"Forecasting Model Comparison - {metric.upper()}"
    )

    plt.ylabel(
        metric.upper()
        if metric == "r2"
        else f"{metric.upper()} (kWh)"
    )

    plt.grid(
        axis="y",
        alpha=0.2
    )

    plt.margins(y=0.15)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{metric}_comparison.png",
        dpi=300
    )

    plt.close()


# Compare average daily forecasting patterns
hours = np.arange(48) / 2

plt.figure(figsize=(12, 6))

plt.plot(
    hours,
    y_test.mean(axis=0),
    label="Actual consumption",
    color="black",
    linewidth=2.5
)

for (name, predictions), colour in zip(
    models.items(), colours
):

    plt.plot(
        hours,
        predictions.mean(axis=0),
        label=name,
        color=colour,
        linewidth=2
    )

plt.xlabel("Hour of day (GMT)")
plt.ylabel("Consumption (kWh per half hour)")
plt.title("Average Daily Forecast Comparison")

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "average_forecast_comparison.png",
    dpi=300
)

plt.close()

print("\nReports saved to:", REPORT_DIR)
print("\nModel comparison completed successfully.")