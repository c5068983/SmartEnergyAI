from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
MODEL_DIR = BASE_DIR / "models/regression/saved"
REPORT_DIR = BASE_DIR / "reports/regression"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load the best validated model
model = joblib.load(
    MODEL_DIR / "best_random_forest.joblib"
)

# Load unseen testing data
with np.load(DATA_DIR / "test_windows.npz") as data:
    X_test = data["X"]
    y_test = data["y"]
    household_ids = data["household_id"]
    forecast_starts = data["forecast_start"]

# Generate predictions
predictions = model.predict(X_test)

baseline = X_test.copy()

assert predictions.shape == y_test.shape

print("RANDOM FOREST FINAL TEST EVALUATION")
print("=" * 60)

print("Testing samples:", len(X_test))
print("Prediction shape:", predictions.shape)

# Calculate evaluation metrics
def evaluate(name, actual, predicted):

    return {
        "model": name,
        "mae": mean_absolute_error(
            actual.ravel(), predicted.ravel()
        ),
        "rmse": np.sqrt(
            mean_squared_error(
                actual.ravel(), predicted.ravel()
            )
        ),
        "r2": r2_score(
            actual.ravel(), predicted.ravel()
        )
    }


results = pd.DataFrame([
    evaluate("Baseline", y_test, baseline),
    evaluate("Random Forest", y_test, predictions)
])

print("\nFINAL TEST RESULTS")
print(results.to_string(index=False))

baseline_mae = results.iloc[0]["mae"]
forest_mae = results.iloc[1]["mae"]

improvement = (
    (baseline_mae - forest_mae)
    / baseline_mae * 100
)

print(f"\nMAE improvement: {improvement:.2f}%")

# Save evaluation results
results.to_csv(
    REPORT_DIR / "test_metrics.csv",
    index=False
)

# Save predictions for later model comparison
np.savez_compressed(
    DATA_DIR / "regression_test_predictions.npz",
    predictions=predictions,
    household_id=household_ids,
    forecast_start=forecast_starts
)

# Half-hour positions
hours = np.arange(48) / 2

# Figure 1: Average daily consumption pattern
plt.figure(figsize=(12, 5))

plt.plot(
    hours,
    y_test.mean(axis=0),
    label="Actual consumption"
)

plt.plot(
    hours,
    predictions.mean(axis=0),
    label="Random Forest"
)

plt.plot(
    hours,
    baseline.mean(axis=0),
    label="Baseline",
    linestyle="--"
)

plt.xlabel("Hour of day (GMT)")
plt.ylabel("Consumption (kWh per half hour)")
plt.title("Average Daily Electricity Forecast")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "average_forecast.png",
    dpi=300
)

plt.close()

# Figure 2: Individual forecasting example
# Use the first test sample, not the best prediction
sample = 0

plt.figure(figsize=(12, 5))

plt.plot(
    hours,
    y_test[sample],
    label="Actual",
    marker="o",
    markersize=3
)

plt.plot(
    hours,
    predictions[sample],
    label="Random Forest"
)

plt.plot(
    hours,
    baseline[sample],
    label="Baseline",
    linestyle="--"
)

plt.title(
    f"24-Hour Forecast - {household_ids[sample]}"
)

plt.xlabel("Hour of day (GMT)")
plt.ylabel("Consumption (kWh per half hour)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "individual_forecast.png",
    dpi=300
)

plt.close()

# Figure 3: Actual vs predicted consumption
plt.figure(figsize=(7, 7))

plt.scatter(
    y_test.ravel(),
    predictions.ravel(),
    alpha=0.1,
    s=5
)

maximum = max(
    y_test.max(),
    predictions.max()
)

plt.plot(
    [0, maximum],
    [0, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual consumption (kWh)")
plt.ylabel("Predicted consumption (kWh)")
plt.title("Random Forest: Actual vs Predicted")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()

# Figure 4: Residual distribution
residuals = y_test - predictions

plt.figure(figsize=(10, 5))

plt.hist(residuals.ravel(), bins=100)

plt.axvline(0, linestyle="--", color="black")

plt.xlabel("Prediction error (kWh)")
plt.ylabel("Frequency")
plt.title("Random Forest Residual Distribution")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "residual_distribution.png",
    dpi=300
)

plt.close()

print("\nReports saved to:", REPORT_DIR)
print("\nFinal Random Forest evaluation completed.")