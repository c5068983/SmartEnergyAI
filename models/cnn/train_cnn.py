"""CNN training, hyperparameter tuning and independent test evaluation."""

import argparse
import shutil
import time
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from torch.utils.data import Dataset, DataLoader
from models.cnn.predict_cnn import EnergyCNN

# Project paths and reproducible training configuration.
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data/splits/forecast_windows"
MODEL_DIR = BASE_DIR / "models/cnn/saved"
REPORT_DIR = BASE_DIR / "reports/cnn"
ORIGINAL_PATH = MODEL_DIR / "best_cnn.pt"
BEST_PATH = MODEL_DIR / "best_tuned_cnn.pt"
EPOCHS = 30
BATCH_SIZE = 64
PATIENCE = 6
SEED = 42
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
INITIAL_CONFIG = {
    "name": "CNN 1",
    "learning_rate": 0.001,
    "loss": "MSE",
}
CONFIGURATIONS = [
    {
        "name": "CNN 2",
        "learning_rate": 0.0005,
        "dropout": 0.3,
        "weight_decay": 0.0001,
        "loss": "MSE",
    },
    {
        "name": "CNN 3",
        "learning_rate": 0.0005,
        "dropout": 0.3,
        "weight_decay": 0.0001,
        "loss": "MAE",
    },
]


def load_windows(split):
    file_path = DATA_DIR / f"{split}_windows.npz"
    with np.load(file_path) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.float32)
    return X, y


def calculate_normalisation():
    X_train, _ = load_windows("train")
    mean = float(X_train.mean())
    std = float(X_train.std())
    if std <= 0:
        raise ValueError("Invalid standard deviation.")
    return mean, std


class EnergyDataset(Dataset):
    def __init__(self, split, mean, std):
        X, y = load_windows(split)
        X = (X - mean) / std
        y = (y - mean) / std
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()
        self.X = self.X.unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


def create_dataloaders(batch_size=BATCH_SIZE):
    mean, std = calculate_normalisation()
    train_dataset = EnergyDataset("train", mean, std)
    validation_dataset = EnergyDataset("validation", mean, std)
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, validation_loader, mean, std


# Shared training and evaluation functions.
def calculate_metrics(actual, predicted):
    """Evaluate electricity forecasts in their original kWh units."""
    actual = actual.ravel()
    predicted = predicted.ravel()
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def train_epoch(model, loader, criterion, optimizer):
    """Perform forward propagation, backpropagation and weight updates."""
    model.train()
    total_loss = 0.0
    for features, targets in loader:
        features = features.to(DEVICE)
        targets = targets.to(DEVICE)
        optimizer.zero_grad()
        predictions = model(features)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * features.size(0)
    return total_loss / len(loader.dataset)


def validate_epoch(model, loader, criterion, mean, std):
    """Evaluate unseen validation samples without updating model weights."""
    model.eval()
    total_loss = 0.0
    predictions = []
    actual = []
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(DEVICE)
            targets = targets.to(DEVICE)
            output = model(features)
            total_loss += criterion(output, targets).item() * features.size(0)
            predictions.append(output.cpu().numpy())
            actual.append(targets.cpu().numpy())
    # Reverse normalisation and prevent negative electricity forecasts.
    predicted = np.maximum(np.concatenate(predictions) * std + mean, 0)
    actual = np.concatenate(actual) * std + mean
    return (
        total_loss / len(loader.dataset),
        calculate_metrics(actual, predicted),
    )


def create_checkpoint(model, mean, std, epoch, metrics, config=None):
    """Preserve the checkpoint format required by existing prediction services."""
    checkpoint = {
        "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "mean": mean,
        "std": std,
        "epoch": epoch,
        "validation_mae": metrics["mae"],
        "validation_rmse": metrics["rmse"],
        "validation_r2": metrics["r2"],
    }
    if config is not None:
        checkpoint["configuration"] = config
    return checkpoint


def fit_configuration(config, initial=False, overall_best=float("inf")):
    """Shared training pipeline for the initial and tuned CNN models."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_loader, val_loader, mean, std = create_dataloaders(BATCH_SIZE)
    model = EnergyCNN().to(DEVICE)
    if "dropout" in config:
        model.network[7].p = config["dropout"]
    criterion = nn.MSELoss() if config["loss"] == "MSE" else nn.L1Loss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0),
    )
    history = []
    best_result = None
    local_best = float("inf")
    no_improvement = 0
    print(f"\nTRAINING {config['name']}")
    print("Device:", DEVICE)
    print("Configuration:", config)
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        val_loss, metrics = validate_epoch(model, val_loader, criterion, mean, std)
        record = {
            "model": config["name"],
            "epoch": epoch,
            **metrics,
        }
        if initial:
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    **metrics,
                    "epoch_time": time.time() - start,
                }
            )
        else:
            history.append(
                {
                    **record,
                    "train_loss": train_loss,
                    "loss_function": config["loss"],
                }
            )
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {train_loss:.6f} | "
            f"MAE: {metrics['mae']:.6f} | "
            f"RMSE: {metrics['rmse']:.6f} | "
            f"R2: {metrics['r2']:.6f}",
            flush=True,
        )
        # Select the best epoch using validation MAE, not test performance.
        if metrics["mae"] < local_best:
            local_best = metrics["mae"]
            best_result = record
            no_improvement = 0
        else:
            no_improvement += 1
        if metrics["mae"] < overall_best:
            overall_best = metrics["mae"]
            checkpoint = create_checkpoint(
                model,
                mean,
                std,
                epoch,
                metrics,
                None if initial else config,
            )
            torch.save(
                checkpoint,
                ORIGINAL_PATH if initial else BEST_PATH,
            )
            print("Best model saved.")
        # Early stopping applies only to the tuned configurations.
        if not initial and no_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break
    return best_result, history, overall_best


def train_cnn():
    """Train the original CNN and save its learning history."""
    start = time.time()
    result, history, _ = fit_configuration(INITIAL_CONFIG, initial=True)
    pd.DataFrame(history).to_csv(REPORT_DIR / "training_history.csv", index=False)
    print("\nCNN TRAINING COMPLETED")
    print("Best result:", result)
    print(f"Training time: {time.time() - start:.2f} seconds")


def tune_cnn():
    """Compare two tuned configurations against the original CNN."""
    original = torch.load(ORIGINAL_PATH, map_location="cpu", weights_only=True)
    # Keep the original checkpoint if neither tuned model improves MAE.
    shutil.copy2(ORIGINAL_PATH, BEST_PATH)
    overall_best = original["validation_mae"]
    results = [
        {
            "model": "CNN 1",
            "epoch": original["epoch"],
            "mae": original["validation_mae"],
            "rmse": original["validation_rmse"],
            "r2": original["validation_r2"],
        }
    ]
    history = []
    for config in CONFIGURATIONS:
        result, records, overall_best = fit_configuration(config, overall_best=overall_best)
        results.append(result)
        history.extend(records)
    results = pd.DataFrame(results).sort_values("mae")
    results.to_csv(REPORT_DIR / "tuning_results.csv", index=False)
    pd.DataFrame(history).to_csv(REPORT_DIR / "tuning_history.csv", index=False)
    print("\nFINAL CNN COMPARISON")
    print(results.to_string(index=False))
    print("Best model:", results.iloc[0]["model"])
    print(f"Best validation MAE: {overall_best:.6f}")


def save_graph(filename):
    """Save consistent report figures and release plotting resources."""
    plt.tight_layout()
    plt.savefig(REPORT_DIR / filename, dpi=300)
    plt.close()
    print("Graph saved:", filename)


def plot_forecast(hours, series, title, filename):
    """Plot actual, CNN and persistence electricity forecasts."""
    plt.figure(figsize=(12, 5))
    for name, values in series.items():
        plt.plot(
            hours,
            values,
            label=name,
            linestyle="--" if name == "Baseline" else "-",
        )
    plt.xlabel("Hour of day (GMT)")
    plt.ylabel("Consumption (kWh per half hour)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    save_graph(filename)


def generate_graphs(actual, predicted, baseline, household_ids):
    """Generate the six existing CNN evaluation figures."""
    hours = np.arange(48) / 2
    plot_forecast(
        hours,
        {
            "Actual consumption": actual.mean(axis=0),
            "CNN": predicted.mean(axis=0),
            "Baseline": baseline.mean(axis=0),
        },
        "CNN Average Daily Electricity Forecast",
        "average_forecast.png",
    )
    plot_forecast(
        hours,
        {
            "Actual": actual[0],
            "CNN": predicted[0],
            "Baseline": baseline[0],
        },
        f"CNN 24-Hour Forecast - {household_ids[0]}",
        "individual_forecast.png",
    )
    # Actual versus predicted values.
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
    plt.title("CNN: Actual vs Predicted")
    plt.legend()
    save_graph("actual_vs_predicted.png")
    # Residual distribution highlights forecast errors.
    plt.figure(figsize=(10, 5))
    plt.hist((actual - predicted).ravel(), bins=100)
    plt.axvline(0, linestyle="--", color="black")
    plt.xlabel("Prediction error (kWh)")
    plt.ylabel("Frequency")
    plt.title("CNN Residual Distribution")
    save_graph("residual_distribution.png")
    # Original training and validation learning curves.
    history = pd.read_csv(REPORT_DIR / "training_history.csv")
    plt.figure(figsize=(10, 5))
    plt.plot(history["epoch"], history["train_loss"], label="Training loss")
    plt.plot(history["epoch"], history["val_loss"], label="Validation loss")
    plt.axvline(
        history.loc[history["mae"].idxmin(), "epoch"],
        linestyle="--",
        label="Best MAE epoch",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Normalised MSE loss")
    plt.title("Original CNN Learning Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    save_graph("learning_curve.png")
    # Compare the three CNN configurations.
    tuning = pd.read_csv(REPORT_DIR / "tuning_results.csv")
    plt.figure(figsize=(8, 5))
    plt.bar(tuning["model"], tuning["mae"])
    plt.axhline(
        0.080434,
        linestyle="--",
        label="Random Forest validation MAE",
    )
    plt.ylabel("Validation MAE (kWh)")
    plt.title("CNN Hyperparameter Tuning Comparison")
    plt.legend()
    save_graph("tuning_comparison.png")


def evaluate_cnn():
    """Evaluate the selected checkpoint using independent test windows."""
    checkpoint = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
    mean = checkpoint["mean"]
    std = checkpoint["std"]
    model = EnergyCNN()
    model.network[7].p = checkpoint.get("configuration", {}).get("dropout", 0.2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()
    with np.load(DATA_DIR / "test_windows.npz") as data:
        X_test = data["X"].astype(np.float32)
        y_test = data["y"].astype(np.float32)
        household_ids = data["household_id"]
        forecast_starts = data["forecast_start"]
    # Apply training-derived normalisation to unseen test inputs.
    inputs = torch.from_numpy((X_test - mean) / std).unsqueeze(1).float()
    predictions = []
    with torch.no_grad():
        for batch in inputs.split(BATCH_SIZE):
            predictions.append(model(batch.to(DEVICE)).cpu().numpy())
    predictions = np.maximum(np.concatenate(predictions) * std + mean, 0)
    assert predictions.shape == y_test.shape
    baseline = X_test.copy()
    results = pd.DataFrame(
        [
            {"model": "Baseline", **calculate_metrics(y_test, baseline)},
            {"model": "CNN", **calculate_metrics(y_test, predictions)},
        ]
    )
    print("\nCNN FINAL TEST EVALUATION")
    print("Device:", DEVICE)
    print("Best epoch:", checkpoint["epoch"])
    print("Testing samples:", len(X_test))
    print("Prediction shape:", predictions.shape)
    print(results.to_string(index=False))
    baseline_mae, cnn_mae = results["mae"]
    if baseline_mae > 0:
        improvement = (baseline_mae - cnn_mae) / baseline_mae * 100
        print(f"MAE improvement: {improvement:.2f}%")
    results.to_csv(REPORT_DIR / "test_metrics.csv", index=False)
    # Preserve aligned predictions required by comparison modules.
    np.savez_compressed(
        DATA_DIR / "cnn_test_predictions.npz",
        predictions=predictions,
        household_id=household_ids,
        forecast_start=forecast_starts,
    )
    generate_graphs(y_test, predictions, baseline, household_ids)
    print("\nCNN evaluation completed successfully.")


def validate_dataset():
    """Verify normalisation and CNN input dimensions."""
    train_loader, val_loader, mean, std = create_dataloaders()
    features, targets = next(iter(train_loader))
    assert features.shape[1:] == (1, 48)
    assert targets.shape[1:] == (48,)
    assert np.isfinite(mean) and np.isfinite(std)
    assert std > 0
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Input shape:", features.shape)
    print("Target shape:", targets.shape)
    print("CNN dataset validation passed.")


def main():
    parser = argparse.ArgumentParser(description="SmartEnergyAI CNN pipeline")
    parser.add_argument(
        "stage",
        choices=["train", "tune", "evaluate", "dataset", "all"],
        nargs="?",
        default="train",
    )
    stage = parser.parse_args().stage
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if stage == "dataset":
        validate_dataset()
    if stage in ("train", "all"):
        train_cnn()
    if stage in ("tune", "all"):
        tune_cnn()
    if stage in ("evaluate", "all"):
        evaluate_cnn()


if __name__ == "__main__":
    main()
