"""Random Forest training, tuning, baseline and test evaluation."""

import argparse
import gc
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# Project paths and model configuration.
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
MODEL_DIR = BASE_DIR / "models/regression/saved"
REPORT_DIR = BASE_DIR / "reports/regression"

ORIGINAL_PATH = MODEL_DIR / "random_forest_regressor.joblib"
BEST_PATH = MODEL_DIR / "best_random_forest.joblib"

COMMON_PARAMETERS = {
    "max_features": 0.7,
    "random_state": 42,
    "n_jobs": 2,
    "verbose": 1,
}

CONFIGURATIONS = {
    "Model 1": {
        "n_estimators": 50,
        "max_depth": 10,
        "min_samples_leaf": 8,
        "max_leaf_nodes": 512,
    },
    "Model 2": {
        "n_estimators": 75,
        "max_depth": 14,
        "min_samples_leaf": 5,
        "max_leaf_nodes": 1024,
    },
    "Model 3": {
        "n_estimators": 100,
        "max_depth": 18,
        "min_samples_leaf": 3,
        "max_leaf_nodes": 2048,
    },
}


def load_dataset(split):
    """Load the requested forecasting dataset."""
    with np.load(DATA_DIR / f"{split}_windows.npz") as data:
        return data["X"], data["y"]


def calculate_metrics(actual, predicted):
    """Calculate regression metrics across all half-hour intervals."""
    assert actual.shape == predicted.shape
    assert np.isfinite(predicted).all()

    actual = actual.ravel()
    predicted = predicted.ravel()

    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def calculate_improvement(baseline_mae, model_mae):
    """Calculate percentage MAE improvement over persistence."""
    return (
        (baseline_mae - model_mae) / baseline_mae * 100
        if baseline_mae > 0 else 0.0
    )


def evaluate_baseline():
    """Use previous-day consumption as the persistence forecast."""
    print("BASELINE FORECASTING REPORT")

    for split in ("train", "validation"):
        X, y = load_dataset(split)

        print(f"\n{split.upper()} RESULTS")
        print("Input shape:", X.shape)
        print("Target shape:", y.shape)
        print(calculate_metrics(y, X))


def fit_model(parameters, X_train, y_train):
    """Train a reproducible multi-output Random Forest."""
    model = RandomForestRegressor(
        **COMMON_PARAMETERS,
        **parameters,
    )

    model.fit(X_train, y_train)
    return model


def train_regression():
    """Train the original Random Forest configuration."""
    X_train, y_train = load_dataset("train")
    X_val, y_val = load_dataset("validation")

    print("RANDOM FOREST REGRESSION")
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    start = time.time()

    model = fit_model(
        CONFIGURATIONS["Model 1"], X_train, y_train
    )

    print(f"Training time: {time.time() - start:.2f} seconds")

    predictions = model.predict(X_val)
    metrics = calculate_metrics(y_val, predictions)
    baseline = calculate_metrics(y_val, X_val)

    print("Validation metrics:", metrics)
    print("Baseline metrics:", baseline)

    improvement = calculate_improvement(
        baseline["mae"], metrics["mae"]
    )

    print(f"MAE improvement: {improvement:.2f}%")

    joblib.dump(model, ORIGINAL_PATH, compress=3)
    print("Model saved:", ORIGINAL_PATH)


def tune_regression():
    """Compare three configurations using validation MAE."""
    X_train, y_train = load_dataset("train")
    X_val, y_val = load_dataset("validation")

    results = []
    best_mae = float("inf")
    best_name = None

    candidate = MODEL_DIR / ".rf_candidate.joblib"
    total_start = time.time()

    print("RANDOM FOREST HYPERPARAMETER TUNING")
    print("Selection criterion: Validation MAE")

    for name, parameters in CONFIGURATIONS.items():
        start = time.time()

        print(f"\nEVALUATING {name}")

        # Reuse the initial model instead of training it twice.
        if name == "Model 1":
            model = joblib.load(ORIGINAL_PATH)
            model.set_params(n_jobs=2, verbose=1)
        else:
            model = fit_model(parameters, X_train, y_train)

        predictions = model.predict(X_val)
        metrics = calculate_metrics(y_val, predictions)
        elapsed = time.time() - start

        # Record model size and complexity alongside accuracy.
        joblib.dump(model, candidate, compress=3)

        size_mb = candidate.stat().st_size / 1024**2
        total_nodes = sum(
            tree.tree_.node_count for tree in model.estimators_
        )

        results.append({
            "model": name,
            **metrics,
            "size_mb": size_mb,
            "total_nodes": total_nodes,
            "elapsed_seconds": elapsed,
        })

        print("Validation metrics:", metrics)
        print(f"Model size: {size_mb:.2f} MB")
        print(f"Total tree nodes: {total_nodes:,}")

        # Select the best model without using the test dataset.
        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_name = name

            candidate.replace(BEST_PATH)
            print("New best model saved.")

        candidate.unlink(missing_ok=True)

        # Release memory before training the next configuration.
        del predictions, model
        gc.collect()

    results = pd.DataFrame(results).sort_values("mae")
    results = results.reset_index(drop=True)

    results.to_csv(
        MODEL_DIR / "tuning_results.csv", index=False
    )

    print("\nFINAL MODEL COMPARISON")
    print(results.to_string(index=False))
    print("Best model:", best_name)
    print(f"Best validation MAE: {best_mae:.6f}")
    print(f"Total tuning time: {time.time() - total_start:.2f}s")


def save_graph(filename):
    """Save report figures and release plotting resources."""
    plt.tight_layout()
    plt.savefig(REPORT_DIR / filename, dpi=300)
    plt.close()

    print("Graph saved:", filename)


def plot_forecast(actual, predicted, baseline, title, filename):
    """Compare actual consumption with both forecasting methods."""
    hours = np.arange(48) / 2

    plt.figure(figsize=(12, 5))
    plt.plot(hours, actual, label="Actual consumption")
    plt.plot(hours, predicted, label="Random Forest")
    plt.plot(hours, baseline, label="Baseline", linestyle="--")

    plt.xlabel("Hour of day (GMT)")
    plt.ylabel("Consumption (kWh per half hour)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)

    save_graph(filename)


def generate_graphs(actual, predicted, baseline, household_ids):
    """Generate the four existing regression evaluation figures."""

    # Average consumption pattern across all test windows.
    plot_forecast(
        actual.mean(axis=0),
        predicted.mean(axis=0),
        baseline.mean(axis=0),
        "Average Daily Electricity Forecast",
        "average_forecast.png",
    )

    # Use the first test sample rather than selecting the best forecast.
    plot_forecast(
        actual[0],
        predicted[0],
        baseline[0],
        f"24-Hour Forecast - {household_ids[0]}",
        "individual_forecast.png",
    )

    # Compare actual and predicted half-hour consumption.
    plt.figure(figsize=(7, 7))
    plt.scatter(actual.ravel(), predicted.ravel(), alpha=0.1, s=5)

    maximum = max(actual.max(), predicted.max())

    plt.plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
        label="Perfect prediction",
    )

    plt.xlabel("Actual consumption (kWh)")
    plt.ylabel("Predicted consumption (kWh)")
    plt.title("Random Forest: Actual vs Predicted")
    plt.legend()

    save_graph("actual_vs_predicted.png")

    # Examine the distribution of forecasting errors.
    plt.figure(figsize=(10, 5))
    plt.hist((actual - predicted).ravel(), bins=100)
    plt.axvline(0, linestyle="--", color="black")

    plt.xlabel("Prediction error (kWh)")
    plt.ylabel("Frequency")
    plt.title("Random Forest Residual Distribution")

    save_graph("residual_distribution.png")


def evaluate_regression():
    """Evaluate the selected model using independent test data."""
    model = joblib.load(BEST_PATH)

    with np.load(DATA_DIR / "test_windows.npz") as data:
        X_test = data["X"]
        y_test = data["y"]
        household_ids = data["household_id"]
        forecast_starts = data["forecast_start"]

    predictions = model.predict(X_test)
    baseline = X_test.copy()

    results = pd.DataFrame([
        {
            "model": "Baseline",
            **calculate_metrics(y_test, baseline),
        },
        {
            "model": "Random Forest",
            **calculate_metrics(y_test, predictions),
        },
    ])

    print("RANDOM FOREST FINAL TEST EVALUATION")
    print("Testing samples:", len(X_test))
    print("Prediction shape:", predictions.shape)
    print(results.to_string(index=False))

    improvement = calculate_improvement(
        results.iloc[0]["mae"],
        results.iloc[1]["mae"],
    )

    print(f"MAE improvement: {improvement:.2f}%")

    results.to_csv(
        REPORT_DIR / "test_metrics.csv", index=False
    )

    # Preserve prediction metadata for downstream model comparisons.
    np.savez_compressed(
        DATA_DIR / "regression_test_predictions.npz",
        predictions=predictions,
        household_id=household_ids,
        forecast_start=forecast_starts,
    )

    generate_graphs(
        y_test, predictions, baseline, household_ids
    )

    print("Random Forest evaluation completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="SmartEnergyAI Random Forest pipeline"
    )

    parser.add_argument(
        "stage",
        choices=["baseline", "train", "tune", "evaluate", "all"],
        nargs="?",
        default="train",
    )

    stage = parser.parse_args().stage

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if stage in ("baseline", "all"):
        evaluate_baseline()

    if stage in ("train", "all"):
        train_regression()

    if stage in ("tune", "all"):
        tune_regression()

    if stage in ("evaluate", "all"):
        evaluate_regression()


if __name__ == "__main__":
    main()
