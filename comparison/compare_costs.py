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

SPLIT_DIR = BASE_DIR / "data/splits"
DATA_DIR = SPLIT_DIR / "forecast_windows"
REPORT_DIR = BASE_DIR / "reports/comparison"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Load testing windows
with np.load(DATA_DIR / "test_windows.npz") as data:

    X_test = data["X"]
    y_test = data["y"]

    household_ids = data["household_id"]
    forecast_starts = data["forecast_start"]


# Load and verify model predictions
def load_predictions(filename):

    with np.load(DATA_DIR / filename) as data:

        np.testing.assert_array_equal(
            data["household_id"],
            household_ids
        )

        np.testing.assert_array_equal(
            data["forecast_start"],
            forecast_starts
        )

        predictions = data["predictions"]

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


# Load historical electricity tariffs
tariff_data = pd.read_parquet(

    SPLIT_DIR / "test.parquet",

    columns=[
        "household_id",
        "timestamp",
        "tariff_type",
        "price_gbp_per_kwh",
        "consumption_kwh"
    ]
)

tariff_data["timestamp"] = pd.to_datetime(
    tariff_data["timestamp"]
).astype("datetime64[us]")


# Generate timestamps for every forecast interval
interval_offsets = (
    np.arange(48) * np.timedelta64(30, "m")
)

timestamps = (
    forecast_starts.astype("datetime64[us]")[:, None]
    + interval_offsets[None, :]
)


# Construct forecasting interval identifiers
forecast_intervals = pd.DataFrame({

    "sample_id": np.repeat(
        np.arange(len(y_test)), 48
    ),

    "interval": np.tile(
        np.arange(48), len(y_test)
    ),

    "household_id": np.repeat(
        household_ids, 48
    ),

    "timestamp": timestamps.ravel()

})


# Match each prediction with its applicable tariff
merged = forecast_intervals.merge(

    tariff_data,

    on=["household_id", "timestamp"],

    how="left",

    validate="one_to_one"
)


merged = merged.sort_values(
    ["sample_id", "interval"]
).reset_index(drop=True)


if merged["price_gbp_per_kwh"].isna().any():

    raise ValueError(
        "Missing electricity tariff prices."
    )


# Verify consumption alignment
np.testing.assert_allclose(

    merged["consumption_kwh"].to_numpy(),

    y_test.ravel(),

    rtol=1e-6,

    atol=1e-6
)


prices = merged[
    "price_gbp_per_kwh"
].to_numpy().reshape(-1, 48)


tariff_groups = merged.groupby("sample_id")[
    "tariff_type"
]

assert tariff_groups.nunique().eq(1).all()

tariff_types = tariff_groups.first().to_numpy()


print("ELECTRICITY COST COMPARISON")
print("=" * 70)

print("Testing samples:", len(y_test))
print("Matched tariff intervals:", len(merged))
print("Consumption and tariff alignment: PASSED")


# Calculate actual daily electricity costs
actual_cost = (
    y_test * prices
).sum(axis=1)


results = []
daily_records = []


# Evaluation function
def evaluate_cost(name, actual, predicted, group):

    return {

        "model": name,

        "tariff_type": group,

        "samples": len(actual),

        "cost_mae_gbp": mean_absolute_error(
            actual, predicted
        ),

        "cost_rmse_gbp": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "cost_r2": r2_score(
            actual, predicted
        ) if len(actual) > 1 else np.nan,

        "mean_actual_cost_gbp": actual.mean(),

        "mean_predicted_cost_gbp": predicted.mean(),

        "total_actual_cost_gbp": actual.sum(),

        "total_predicted_cost_gbp": predicted.sum(),

        "daily_cost_bias_gbp": (
            predicted - actual
        ).mean(),

        "aggregate_cost_bias_percent": (
            (predicted.sum() - actual.sum())
            / actual.sum() * 100
        ) if actual.sum() > 0 else np.nan

    }


for name, predictions in models.items():

    predicted_cost = (
        predictions * prices
    ).sum(axis=1)


    # Overall cost comparison
    results.append(

        evaluate_cost(
            name,
            actual_cost,
            predicted_cost,
            "All"
        )

    )


    # Separate comparison by tariff type
    for tariff_type in np.unique(tariff_types):

        mask = tariff_types == tariff_type

        results.append(

            evaluate_cost(
                name,
                actual_cost[mask],
                predicted_cost[mask],
                tariff_type
            )

        )


    # Save individual daily cost estimates
    daily_records.append(pd.DataFrame({

        "household_id": household_ids,

        "forecast_start": forecast_starts,

        "tariff_type": tariff_types,

        "model": name,

        "actual_cost_gbp": actual_cost,

        "predicted_cost_gbp": predicted_cost,

        "cost_error_gbp": (
            predicted_cost - actual_cost
        )

    }))


results_df = pd.DataFrame(results)

daily_df = pd.concat(
    daily_records,
    ignore_index=True
)


overall = results_df[
    results_df["tariff_type"] == "All"
]


print("\nOVERALL ELECTRICITY COST PERFORMANCE")
print("=" * 70)

print(overall.to_string(index=False))


print("\nTARIFF-SPECIFIC PERFORMANCE")
print("=" * 70)

print(

    results_df[
        results_df["tariff_type"] != "All"
    ].to_string(index=False)

)


# Export reports
results_df.to_csv(

    REPORT_DIR / "electricity_cost_comparison.csv",

    index=False
)

results_df.to_json(

    REPORT_DIR / "electricity_cost_comparison.json",

    orient="records",

    indent=4
)

daily_df.to_csv(

    REPORT_DIR / "daily_cost_predictions.csv",

    index=False
)


# Visualisation configuration
colours = ["#94a3b8", "#2563eb", "#16a34a"]


# Figure 1: Daily cost forecasting error
plt.figure(figsize=(9, 5))

bars = plt.bar(

    overall["model"],

    overall["cost_mae_gbp"],

    color=colours
)

plt.bar_label(bars, fmt="£%.4f", padding=5)

plt.title("Daily Electricity Cost Forecasting Error")

plt.ylabel("Daily MAE (£)")

plt.grid(axis="y", alpha=0.2)

plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(

    REPORT_DIR / "electricity_cost_mae.png",

    dpi=300
)

plt.close()


# Figure 2: Actual versus predicted total cost
plt.figure(figsize=(10, 5))

labels = ["Actual"] + overall["model"].tolist()

values = [

    actual_cost.sum(),

    *overall["total_predicted_cost_gbp"].tolist()
]

bars = plt.bar(

    labels,

    values,

    color=["#334155"] + colours
)

plt.bar_label(bars, fmt="£%.2f", padding=5)

plt.title("Aggregate Electricity Cost Comparison")

plt.ylabel("Total electricity cost (£)")

plt.margins(y=0.15)
plt.tight_layout()

plt.savefig(

    REPORT_DIR / "total_cost_comparison.png",

    dpi=300
)

plt.close()


# Figure 3: Aggregate cost bias
plt.figure(figsize=(9, 5))

bars = plt.bar(

    overall["model"],

    overall["aggregate_cost_bias_percent"],

    color=colours
)

plt.bar_label(bars, fmt="%.2f%%", padding=4)

plt.axhline(0, color="black", linewidth=0.8)

plt.title("Electricity Cost Estimation Bias")

plt.ylabel("Aggregate cost bias (%)")

plt.margins(y=0.20)
plt.tight_layout()

plt.savefig(

    REPORT_DIR / "electricity_cost_bias.png",

    dpi=300
)

plt.close()


print("\nReports saved to:", REPORT_DIR)

print("\nElectricity cost comparison completed.")