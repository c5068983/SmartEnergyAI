from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
REPORT_DIR = BASE_DIR / "reports/comparison"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
colours = {"Baseline": "#94a3b8", "Random Forest": "#2563eb", "CNN": "#16a34a"}
# Load actual test consumption and corresponding household metadata.
with np.load(DATA_DIR / "test_windows.npz") as data:
    X_test = data["X"]
    y_test = data["y"]
    household_ids = data["household_id"]
    forecast_starts = data["forecast_start"]


def load_predictions(filename):
    """Load predictions and verify household and timestamp alignment."""
    with np.load(DATA_DIR / filename) as data:
        predictions = data["predictions"]
        np.testing.assert_array_equal(data["household_id"], household_ids)
        np.testing.assert_array_equal(data["forecast_start"], forecast_starts)
    assert predictions.shape == y_test.shape
    assert np.isfinite(predictions).all()
    return predictions


models = {
    "Baseline": X_test.copy(),
    "Random Forest": load_predictions("regression_test_predictions.npz"),
    "CNN": load_predictions("cnn_test_predictions.npz"),
}


def save_results(df, filename):
    """Preserve CSV and JSON reports used by the analytics dashboard."""
    df.to_csv(REPORT_DIR / f"{filename}.csv", index=False)
    df.to_json(REPORT_DIR / f"{filename}.json", orient="records", indent=4)


def save_table(rows, filename, title=None):
    """Create and save an evaluation table."""
    df = pd.DataFrame(rows)
    if title:
        print(f"\n{title}")
        print(df.to_string(index=False))
    save_results(df, filename)
    return df


def error_metrics(actual, predicted):
    """Calculate common regression error metrics."""
    return {
        "mae": mean_absolute_error(actual.ravel(), predicted.ravel()),
        "rmse": np.sqrt(mean_squared_error(actual.ravel(), predicted.ravel())),
        "bias": (predicted - actual).mean(),
    }


def save_graph(filename):
    """Save the current evaluation figure at publication resolution."""
    plt.tight_layout()
    plt.savefig(REPORT_DIR / filename, dpi=300)
    plt.close()


def analyse_daily_consumption():
    """Evaluate accuracy of total daily electricity consumption."""
    actual_daily = y_test.sum(axis=1)
    rows = []
    for name, predictions in models.items():
        predicted_daily = predictions.sum(axis=1)
        metrics = error_metrics(actual_daily, predicted_daily)
        rows.append(
            {
                "model": name,
                "daily_mae": metrics["mae"],
                "daily_rmse": metrics["rmse"],
                "daily_r2": r2_score(actual_daily, predicted_daily),
                "mean_actual_kwh": actual_daily.mean(),
                "mean_predicted_kwh": predicted_daily.mean(),
                "daily_bias": metrics["bias"],
            }
        )
    return save_table(rows, "daily_consumption_comparison", "DAILY TOTAL CONSUMPTION ANALYSIS")


def analyse_prediction_bias():
    """Measure systematic overestimation and underestimation."""
    rows = []
    for name, predictions in models.items():
        errors = predictions - y_test
        rows.append(
            {
                "model": name,
                "mean_bias_kwh": errors.mean(),
                "underestimation_percent": np.mean(errors < 0) * 100,
                "overestimation_percent": np.mean(errors > 0) * 100,
                "exact_prediction_percent": np.mean(errors == 0) * 100,
                "total_actual_kwh": y_test.sum(),
                "total_predicted_kwh": predictions.sum(),
                "aggregate_bias_percent": errors.sum() / y_test.sum() * 100,
            }
        )
    return save_table(rows, "prediction_bias", "PREDICTION BIAS ANALYSIS")


def analyse_half_hour_performance():
    """Evaluate forecasting errors across all 48 daily intervals."""
    rows = []
    for name, predictions in models.items():
        for interval in range(48):
            actual = y_test[:, interval]
            predicted = predictions[:, interval]
            metrics = error_metrics(actual, predicted)
            rows.append(
                {
                    "model": name,
                    "interval": interval,
                    "time": f"{interval // 2:02d}:{interval % 2 * 30:02d}",
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "mean_actual": actual.mean(),
                    "mean_predicted": predicted.mean(),
                    "bias": metrics["bias"],
                }
            )
    df = save_table(rows, "half_hour_performance")
    # Compare forecasting errors throughout the day.
    plt.figure(figsize=(12, 6))
    for name in models:
        subset = df[df["model"] == name]
        plt.plot(subset["interval"] / 2, subset["mae"], label=name, color=colours[name], linewidth=2)
    plt.xlabel("Hour of day (GMT)")
    plt.ylabel("MAE (kWh per half hour)")
    plt.title("Half-Hour Forecasting Error Comparison")
    plt.legend()
    plt.grid(alpha=0.2)
    save_graph("half_hour_mae.png")
    return df


def analyse_peak_consumption():
    """Evaluate forecasting performance during high-consumption intervals."""
    # Derive the peak threshold exclusively from training data.
    with np.load(DATA_DIR / "train_windows.npz") as data:
        peak_threshold = float(np.quantile(data["y"], 0.90))
    peak_mask = y_test >= peak_threshold
    actual_peak = y_test[peak_mask]
    rows = []
    for name, predictions in models.items():
        predicted_peak = predictions[peak_mask]
        metrics = error_metrics(actual_peak, predicted_peak)
        rows.append(
            {
                "model": name,
                "peak_threshold_kwh": peak_threshold,
                "peak_intervals": int(peak_mask.sum()),
                "peak_mae": metrics["mae"],
                "peak_rmse": metrics["rmse"],
                "peak_bias": metrics["bias"],
                "mean_actual_peak": actual_peak.mean(),
                "mean_predicted_peak": predicted_peak.mean(),
            }
        )
    print(f"\nPeak threshold: {peak_threshold:.6f} kWh")
    print("Peak intervals:", int(peak_mask.sum()))
    return save_table(rows, "peak_consumption_comparison", "PEAK CONSUMPTION ANALYSIS")


def analyse_daily_maximum():
    """Compare predicted and actual maximum half-hour consumption."""
    actual_maximum = y_test.max(axis=1)
    rows = []
    for name, predictions in models.items():
        predicted_maximum = predictions.max(axis=1)
        rows.append(
            {
                "model": name,
                "maximum_mae": mean_absolute_error(actual_maximum, predicted_maximum),
                "mean_actual_maximum": actual_maximum.mean(),
                "mean_predicted_maximum": predicted_maximum.mean(),
                "maximum_bias": (predicted_maximum - actual_maximum).mean(),
            }
        )
    return save_table(rows, "daily_maximum_comparison", "DAILY MAXIMUM CONSUMPTION ANALYSIS")


def analyse_household_performance():
    """Compare model performance separately for each test household."""
    rows = []
    for household in np.unique(household_ids):
        mask = household_ids == household
        actual = y_test[mask]
        for name, predictions in models.items():
            metrics = error_metrics(actual, predictions[mask])
            rows.append({"household_id": household, "model": name, "samples": int(mask.sum()), **metrics})
    df = save_table(rows, "household_performance")
    # Determine which trained model achieves lower household-level MAE.
    comparison = df.pivot(index="household_id", columns="model", values="mae")
    cnn_wins = (comparison["CNN"] < comparison["Random Forest"]).sum()
    rf_wins = (comparison["Random Forest"] < comparison["CNN"]).sum()
    ties = len(comparison) - cnn_wins - rf_wins
    print("\nHOUSEHOLD PERFORMANCE SUMMARY")
    print("Households evaluated:", len(comparison))
    print("CNN wins:", cnn_wins)
    print("Random Forest wins:", rf_wins)
    print("Ties:", ties)
    plt.figure(figsize=(8, 5))
    bars = plt.bar(["Random Forest", "CNN", "Ties"], [rf_wins, cnn_wins, ties], color=["#2563eb", "#16a34a", "#94a3b8"])
    plt.bar_label(bars, padding=4)
    plt.ylabel("Number of households")
    plt.title("Household-Level MAE Comparison")
    plt.margins(y=0.15)
    save_graph("household_model_wins.png")
    return df


def plot_comparison(df, metric, title, ylabel, filename):
    """Shared bar-chart function for numerical model comparisons."""
    plt.figure(figsize=(9, 5))
    bars = plt.bar(df["model"], df[metric], color=[colours[name] for name in df["model"]], width=0.55)
    plt.bar_label(bars, fmt="%.4f", padding=4)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(axis="y", alpha=0.2)
    plt.margins(y=0.20)
    save_graph(filename)


def analyse_errors():
    print("ADVANCED FORECASTING ERROR ANALYSIS")
    daily_df = analyse_daily_consumption()
    bias_df = analyse_prediction_bias()
    analyse_half_hour_performance()
    peak_df = analyse_peak_consumption()
    maximum_df = analyse_daily_maximum()
    analyse_household_performance()
    # Generate the main regression comparison figures.
    charts = [
        (daily_df, "daily_mae", "Daily Total Consumption MAE", "MAE (kWh per day)", "daily_consumption_mae.png"),
        (
            peak_df,
            "peak_mae",
            "Peak Consumption Forecasting Error",
            "MAE (kWh per half hour)",
            "peak_consumption_mae.png",
        ),
        (
            bias_df,
            "aggregate_bias_percent",
            "Aggregate Consumption Prediction Bias",
            "Prediction bias (%)",
            "prediction_bias.png",
        ),
        (
            maximum_df,
            "maximum_mae",
            "Daily Maximum Consumption Error",
            "MAE (kWh per half hour)",
            "daily_maximum_mae.png",
        ),
    ]
    for chart in charts:
        plot_comparison(*chart)
    print("\nReports saved to:", REPORT_DIR)
    print("\nAdvanced error analysis completed successfully.")


def compare_overall_models():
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
            "mae": mean_absolute_error(y_test.ravel(), predicted.ravel()),
            "rmse": np.sqrt(mean_squared_error(y_test.ravel(), predicted.ravel())),
            "r2": r2_score(y_test.ravel(), predicted.ravel()),
        }

    results = pd.DataFrame([evaluate_model(name, predictions) for name, predictions in models.items()])
    baseline_mae = results.loc[results["model"] == "Baseline", "mae"].iloc[0]
    results["mae_improvement_percent"] = (baseline_mae - results["mae"]) / baseline_mae * 100
    print("\nOVERALL TEST PERFORMANCE")
    print("=" * 70)
    print(results.to_string(index=False))
    # Save comparison metrics
    results.to_csv(REPORT_DIR / "overall_comparison.csv", index=False)
    # Export metrics for future web integration
    results.to_json(REPORT_DIR / "overall_comparison.json", orient="records", indent=4)
    # Identify best observed test metrics
    print("\nPERFORMANCE SUMMARY")
    print("=" * 70)
    print("Lowest MAE:", results.loc[results["mae"].idxmin(), "model"])
    print("Lowest RMSE:", results.loc[results["rmse"].idxmin(), "model"])
    print("Highest R2:", results.loc[results["r2"].idxmax(), "model"])
    print("Default forecasting model: CNN")
    print("Selection criterion: Validation MAE")
    # Graphs
    colours = ["#94a3b8", "#2563eb", "#16a34a"]
    for metric in ["mae", "rmse", "r2"]:
        plt.figure(figsize=(9, 5))
        bars = plt.bar(results["model"], results[metric], color=colours, width=0.55)
        plt.bar_label(bars, fmt="%.6f", padding=5)
        plt.title(f"Forecasting Model Comparison - {metric.upper()}")
        plt.ylabel(metric.upper() if metric == "r2" else f"{metric.upper()} (kWh)")
        plt.grid(axis="y", alpha=0.2)
        plt.margins(y=0.15)
        plt.tight_layout()
        plt.savefig(REPORT_DIR / f"{metric}_comparison.png", dpi=300)
        plt.close()
    # Compare average daily forecasting patterns
    hours = np.arange(48) / 2
    plt.figure(figsize=(12, 6))
    plt.plot(hours, y_test.mean(axis=0), label="Actual consumption", color="black", linewidth=2.5)
    for (name, predictions), colour in zip(models.items(), colours):
        plt.plot(hours, predictions.mean(axis=0), label=name, color=colour, linewidth=2)
    plt.xlabel("Hour of day (GMT)")
    plt.ylabel("Consumption (kWh per half hour)")
    plt.title("Average Daily Forecast Comparison")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "average_forecast_comparison.png", dpi=300)
    plt.close()
    print("\nReports saved to:", REPORT_DIR)
    print("\nModel comparison completed successfully.")


def compare_electricity_costs():
    SPLIT_DIR = BASE_DIR / "data/splits"
    # Load historical electricity tariffs
    tariff_data = pd.read_parquet(
        SPLIT_DIR / "test.parquet",
        columns=["household_id", "timestamp", "tariff_type", "price_gbp_per_kwh", "consumption_kwh"],
    )
    tariff_data["timestamp"] = pd.to_datetime(tariff_data["timestamp"]).astype("datetime64[us]")
    # Generate timestamps for every forecast interval
    interval_offsets = np.arange(48) * np.timedelta64(30, "m")
    timestamps = forecast_starts.astype("datetime64[us]")[:, None] + interval_offsets[None, :]
    # Construct forecasting interval identifiers
    forecast_intervals = pd.DataFrame(
        {
            "sample_id": np.repeat(np.arange(len(y_test)), 48),
            "interval": np.tile(np.arange(48), len(y_test)),
            "household_id": np.repeat(household_ids, 48),
            "timestamp": timestamps.ravel(),
        }
    )
    # Match each prediction with its applicable tariff
    merged = forecast_intervals.merge(tariff_data, on=["household_id", "timestamp"], how="left", validate="one_to_one")
    merged = merged.sort_values(["sample_id", "interval"]).reset_index(drop=True)
    if merged["price_gbp_per_kwh"].isna().any():
        raise ValueError("Missing electricity tariff prices.")
    # Verify consumption alignment
    np.testing.assert_allclose(merged["consumption_kwh"].to_numpy(), y_test.ravel(), rtol=1e-6, atol=1e-6)
    prices = merged["price_gbp_per_kwh"].to_numpy().reshape(-1, 48)
    tariff_groups = merged.groupby("sample_id")["tariff_type"]
    assert tariff_groups.nunique().eq(1).all()
    tariff_types = tariff_groups.first().to_numpy()
    print("ELECTRICITY COST COMPARISON")
    print("=" * 70)
    print("Testing samples:", len(y_test))
    print("Matched tariff intervals:", len(merged))
    print("Consumption and tariff alignment: PASSED")
    # Calculate actual daily electricity costs
    actual_cost = (y_test * prices).sum(axis=1)
    results = []
    daily_records = []

    # Evaluation function
    def evaluate_cost(name, actual, predicted, group):
        return {
            "model": name,
            "tariff_type": group,
            "samples": len(actual),
            "cost_mae_gbp": mean_absolute_error(actual, predicted),
            "cost_rmse_gbp": np.sqrt(mean_squared_error(actual, predicted)),
            "cost_r2": r2_score(actual, predicted) if len(actual) > 1 else np.nan,
            "mean_actual_cost_gbp": actual.mean(),
            "mean_predicted_cost_gbp": predicted.mean(),
            "total_actual_cost_gbp": actual.sum(),
            "total_predicted_cost_gbp": predicted.sum(),
            "daily_cost_bias_gbp": (predicted - actual).mean(),
            "aggregate_cost_bias_percent": ((predicted.sum() - actual.sum()) / actual.sum() * 100)
            if actual.sum() > 0
            else np.nan,
        }

    for name, predictions in models.items():
        predicted_cost = (predictions * prices).sum(axis=1)
        # Overall cost comparison
        results.append(evaluate_cost(name, actual_cost, predicted_cost, "All"))
        # Separate comparison by tariff type
        for tariff_type in np.unique(tariff_types):
            mask = tariff_types == tariff_type
            results.append(evaluate_cost(name, actual_cost[mask], predicted_cost[mask], tariff_type))
        # Save individual daily cost estimates
        daily_records.append(
            pd.DataFrame(
                {
                    "household_id": household_ids,
                    "forecast_start": forecast_starts,
                    "tariff_type": tariff_types,
                    "model": name,
                    "actual_cost_gbp": actual_cost,
                    "predicted_cost_gbp": predicted_cost,
                    "cost_error_gbp": (predicted_cost - actual_cost),
                }
            )
        )
    results_df = pd.DataFrame(results)
    daily_df = pd.concat(daily_records, ignore_index=True)
    overall = results_df[results_df["tariff_type"] == "All"]
    print("\nOVERALL ELECTRICITY COST PERFORMANCE")
    print("=" * 70)
    print(overall.to_string(index=False))
    print("\nTARIFF-SPECIFIC PERFORMANCE")
    print("=" * 70)
    print(results_df[results_df["tariff_type"] != "All"].to_string(index=False))
    # Export reports
    results_df.to_csv(REPORT_DIR / "electricity_cost_comparison.csv", index=False)
    results_df.to_json(REPORT_DIR / "electricity_cost_comparison.json", orient="records", indent=4)
    daily_df.to_csv(REPORT_DIR / "daily_cost_predictions.csv", index=False)
    # Visualisation configuration
    colours = ["#94a3b8", "#2563eb", "#16a34a"]
    # Figure 1: Daily cost forecasting error
    plt.figure(figsize=(9, 5))
    bars = plt.bar(overall["model"], overall["cost_mae_gbp"], color=colours)
    plt.bar_label(bars, fmt="£%.4f", padding=5)
    plt.title("Daily Electricity Cost Forecasting Error")
    plt.ylabel("Daily MAE (£)")
    plt.grid(axis="y", alpha=0.2)
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "electricity_cost_mae.png", dpi=300)
    plt.close()
    # Figure 2: Actual versus predicted total cost
    plt.figure(figsize=(10, 5))
    labels = ["Actual"] + overall["model"].tolist()
    values = [actual_cost.sum(), *overall["total_predicted_cost_gbp"].tolist()]
    bars = plt.bar(labels, values, color=["#334155"] + colours)
    plt.bar_label(bars, fmt="£%.2f", padding=5)
    plt.title("Aggregate Electricity Cost Comparison")
    plt.ylabel("Total electricity cost (£)")
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "total_cost_comparison.png", dpi=300)
    plt.close()
    # Figure 3: Aggregate cost bias
    plt.figure(figsize=(9, 5))
    bars = plt.bar(overall["model"], overall["aggregate_cost_bias_percent"], color=colours)
    plt.bar_label(bars, fmt="%.2f%%", padding=4)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Electricity Cost Estimation Bias")
    plt.ylabel("Aggregate cost bias (%)")
    plt.margins(y=0.20)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "electricity_cost_bias.png", dpi=300)
    plt.close()
    print("\nReports saved to:", REPORT_DIR)
    print("\nElectricity cost comparison completed.")


if __name__ == "__main__":
    compare_overall_models()
    analyse_errors()
    compare_electricity_costs()
