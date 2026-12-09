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


# Load actual consumption
with np.load(DATA_DIR / "test_windows.npz") as data:

    X_test = data["X"]
    y_test = data["y"]

    household_ids = data["household_id"]
    forecast_starts = data["forecast_start"]


# Load and verify predictions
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

    assert predictions.shape == y_test.shape
    assert np.isfinite(predictions).all()

    return predictions


models = {

    "Baseline": X_test.copy(),

    "Random Forest": load_predictions(
        "regression_test_predictions.npz"
    ),

    "CNN": load_predictions(
        "cnn_test_predictions.npz"
    )
}


colours = {
    "Baseline": "#94a3b8",
    "Random Forest": "#2563eb",
    "CNN": "#16a34a"
}


# Save results as CSV and JSON
def save_results(df, filename):

    df.to_csv(
        REPORT_DIR / f"{filename}.csv",
        index=False
    )

    df.to_json(
        REPORT_DIR / f"{filename}.json",
        orient="records",
        indent=4
    )


print("ADVANCED FORECASTING ERROR ANALYSIS")
print("=" * 70)


# ==================================================
# 1. DAILY TOTAL CONSUMPTION ANALYSIS
# ==================================================

actual_daily = y_test.sum(axis=1)

daily_results = []

for name, predictions in models.items():

    predicted_daily = predictions.sum(axis=1)

    daily_results.append({

        "model": name,

        "daily_mae": mean_absolute_error(
            actual_daily,
            predicted_daily
        ),

        "daily_rmse": np.sqrt(
            mean_squared_error(
                actual_daily,
                predicted_daily
            )
        ),

        "daily_r2": r2_score(
            actual_daily,
            predicted_daily
        ),

        "mean_actual_kwh": actual_daily.mean(),

        "mean_predicted_kwh": predicted_daily.mean(),

        "daily_bias": (
            predicted_daily - actual_daily
        ).mean()

    })


daily_df = pd.DataFrame(daily_results)

print("\nDAILY TOTAL CONSUMPTION ANALYSIS")
print("=" * 70)
print(daily_df.to_string(index=False))

save_results(daily_df, "daily_consumption_comparison")


# ==================================================
# 2. PREDICTION BIAS ANALYSIS
# ==================================================

bias_results = []

for name, predictions in models.items():

    errors = predictions - y_test

    bias_results.append({

        "model": name,

        "mean_bias_kwh": errors.mean(),

        "underestimation_percent": (
            np.mean(errors < 0) * 100
        ),

        "overestimation_percent": (
            np.mean(errors > 0) * 100
        ),

        "exact_prediction_percent": (
            np.mean(errors == 0) * 100
        ),

        "total_actual_kwh": y_test.sum(),

        "total_predicted_kwh": predictions.sum(),

        "aggregate_bias_percent": (
            errors.sum() / y_test.sum() * 100
        )

    })


bias_df = pd.DataFrame(bias_results)

print("\nPREDICTION BIAS ANALYSIS")
print("=" * 70)
print(bias_df.to_string(index=False))

save_results(bias_df, "prediction_bias")


# ==================================================
# 3. HALF-HOUR PERFORMANCE ANALYSIS
# ==================================================

interval_results = []

for name, predictions in models.items():

    for interval in range(48):

        actual = y_test[:, interval]
        predicted = predictions[:, interval]

        hour = interval // 2
        minute = (interval % 2) * 30

        interval_results.append({

            "model": name,

            "interval": interval,

            "time": f"{hour:02d}:{minute:02d}",

            "mae": mean_absolute_error(
                actual,
                predicted
            ),

            "rmse": np.sqrt(
                mean_squared_error(
                    actual,
                    predicted
                )
            ),

            "mean_actual": actual.mean(),

            "mean_predicted": predicted.mean(),

            "bias": (predicted - actual).mean()

        })


interval_df = pd.DataFrame(interval_results)

save_results(
    interval_df,
    "half_hour_performance"
)

plt.figure(figsize=(12, 6))

for name in models:

    subset = interval_df[
        interval_df["model"] == name
    ]

    plt.plot(

        subset["interval"] / 2,

        subset["mae"],

        label=name,

        color=colours[name],

        linewidth=2
    )


plt.xlabel("Hour of day (GMT)")
plt.ylabel("MAE (kWh per half hour)")
plt.title("Half-Hour Forecasting Error Comparison")

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "half_hour_mae.png",
    dpi=300
)

plt.close()


# ==================================================
# 4. PEAK CONSUMPTION ANALYSIS
# ==================================================

# Calculate the peak threshold using training data only
with np.load(DATA_DIR / "train_windows.npz") as data:

    training_targets = data["y"]


peak_threshold = float(
    np.quantile(training_targets, 0.90)
)

# Select actual high-consumption test intervals
peak_mask = y_test >= peak_threshold

peak_results = []

for name, predictions in models.items():

    actual_peak = y_test[peak_mask]
    predicted_peak = predictions[peak_mask]

    peak_results.append({

        "model": name,

        "peak_threshold_kwh": peak_threshold,

        "peak_intervals": int(peak_mask.sum()),

        "peak_mae": mean_absolute_error(
            actual_peak,
            predicted_peak
        ),

        "peak_rmse": np.sqrt(
            mean_squared_error(
                actual_peak,
                predicted_peak
            )
        ),

        "peak_bias": (
            predicted_peak - actual_peak
        ).mean(),

        "mean_actual_peak": actual_peak.mean(),

        "mean_predicted_peak": predicted_peak.mean()

    })


peak_df = pd.DataFrame(peak_results)

print("\nPEAK CONSUMPTION ANALYSIS")
print("=" * 70)

print(f"Peak threshold: {peak_threshold:.6f} kWh")
print("Peak intervals:", int(peak_mask.sum()))

print(peak_df.to_string(index=False))

save_results(
    peak_df,
    "peak_consumption_comparison"
)


# ==================================================
# 5. DAILY MAXIMUM CONSUMPTION
# ==================================================

actual_maximum = y_test.max(axis=1)

maximum_results = []

for name, predictions in models.items():

    predicted_maximum = predictions.max(axis=1)

    maximum_results.append({

        "model": name,

        "maximum_mae": mean_absolute_error(
            actual_maximum,
            predicted_maximum
        ),

        "mean_actual_maximum": actual_maximum.mean(),

        "mean_predicted_maximum": (
            predicted_maximum.mean()
        ),

        "maximum_bias": (
            predicted_maximum - actual_maximum
        ).mean()

    })


maximum_df = pd.DataFrame(maximum_results)

print("\nDAILY MAXIMUM CONSUMPTION ANALYSIS")
print("=" * 70)
print(maximum_df.to_string(index=False))

save_results(
    maximum_df,
    "daily_maximum_comparison"
)


# ==================================================
# 6. HOUSEHOLD-WISE PERFORMANCE
# ==================================================

household_results = []

for household in np.unique(household_ids):

    mask = household_ids == household

    actual = y_test[mask]

    for name, predictions in models.items():

        predicted = predictions[mask]

        household_results.append({

            "household_id": household,

            "model": name,

            "samples": int(mask.sum()),

            "mae": mean_absolute_error(
                actual.ravel(),
                predicted.ravel()
            ),

            "rmse": np.sqrt(
                mean_squared_error(
                    actual.ravel(),
                    predicted.ravel()
                )
            ),

            "bias": (
                predicted - actual
            ).mean()

        })


household_df = pd.DataFrame(household_results)

save_results(
    household_df,
    "household_performance"
)


# Compare CNN and Random Forest household wins
household_comparison = household_df.pivot(

    index="household_id",

    columns="model",

    values="mae"
)


cnn_wins = (
    household_comparison["CNN"]
    < household_comparison["Random Forest"]
).sum()

rf_wins = (
    household_comparison["Random Forest"]
    < household_comparison["CNN"]
).sum()

ties = len(household_comparison) - cnn_wins - rf_wins

print("\nHOUSEHOLD PERFORMANCE SUMMARY")
print("=" * 70)

print("Households evaluated:", len(household_comparison))
print("CNN wins:", cnn_wins)
print("Random Forest wins:", rf_wins)
print("Ties:", ties)


# ==================================================
# 7. COMPARISON VISUALISATIONS
# ==================================================

chart_configurations = [

    (
        daily_df,
        "daily_mae",
        "Daily Total Consumption MAE",
        "MAE (kWh per day)",
        "daily_consumption_mae.png"
    ),

    (
        peak_df,
        "peak_mae",
        "Peak Consumption Forecasting Error",
        "MAE (kWh per half hour)",
        "peak_consumption_mae.png"
    ),

    (
        bias_df,
        "aggregate_bias_percent",
        "Aggregate Consumption Prediction Bias",
        "Prediction bias (%)",
        "prediction_bias.png"
    ),

    (
        maximum_df,
        "maximum_mae",
        "Daily Maximum Consumption Error",
        "MAE (kWh per half hour)",
        "daily_maximum_mae.png"
    )

]


for df, metric, title, ylabel, filename in chart_configurations:

    plt.figure(figsize=(9, 5))

    bars = plt.bar(

        df["model"],

        df[metric],

        color=[
            colours[name]
            for name in df["model"]
        ],

        width=0.55
    )

    plt.bar_label(
        bars,
        fmt="%.4f",
        padding=4
    )

    plt.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    plt.title(title)
    plt.ylabel(ylabel)

    plt.grid(axis="y", alpha=0.2)

    plt.margins(y=0.20)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / filename,
        dpi=300
    )

    plt.close()


# Household wins visualisation
plt.figure(figsize=(8, 5))

bars = plt.bar(

    ["Random Forest", "CNN", "Ties"],

    [rf_wins, cnn_wins, ties],

    color=["#2563eb", "#16a34a", "#94a3b8"]
)

plt.bar_label(bars, padding=4)

plt.ylabel("Number of households")
plt.title("Household-Level MAE Comparison")

plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "household_model_wins.png",
    dpi=300
)

plt.close()


# ==================================================
# COMPLETION
# ==================================================

print("\nReports saved to:", REPORT_DIR)

print("\nAdvanced error analysis completed successfully.")