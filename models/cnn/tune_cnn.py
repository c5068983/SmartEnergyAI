from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from dataset import create_dataloaders
from model import EnergyCNN


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "models/cnn/saved"
REPORT_DIR = BASE_DIR / "reports/cnn"

ORIGINAL_PATH = MODEL_DIR / "best_cnn.pt"
BEST_PATH = MODEL_DIR / "best_tuned_cnn.pt"

EPOCHS = 30
PATIENCE = 6
BATCH_SIZE = 64
SEED = 42

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Preserve the original model
original = torch.load(
    ORIGINAL_PATH,
    map_location="cpu",
    weights_only=True
)

shutil.copy2(ORIGINAL_PATH, BEST_PATH)

best_mae = original["validation_mae"]
best_model = "CNN 1"

results = [{
    "model": "CNN 1",
    "epoch": original["epoch"],
    "mae": original["validation_mae"],
    "rmse": original["validation_rmse"],
    "r2": original["validation_r2"]
}]

configurations = [
    {
        "name": "CNN 2",
        "learning_rate": 0.0005,
        "dropout": 0.3,
        "weight_decay": 0.0001,
        "loss": "MSE"
    },
    {
        "name": "CNN 3",
        "learning_rate": 0.0005,
        "dropout": 0.3,
        "weight_decay": 0.0001,
        "loss": "MAE"
    }
]

history = []

print("CNN HYPERPARAMETER TUNING")
print("=" * 70)
print("Device:", device)
print(f"Original CNN MAE: {best_mae:.6f}")

for config in configurations:

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_loader, val_loader, mean, std = (
        create_dataloaders(BATCH_SIZE)
    )

    model = EnergyCNN().to(device)

    # Update dropout without changing model dimensions
    model.network[7].p = config["dropout"]

    if config["loss"] == "MSE":
        criterion = nn.MSELoss()
    else:
        criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    local_best = float("inf")
    local_result = None
    no_improvement = 0

    print(f"\nTRAINING {config['name']}")
    print("=" * 70)
    print(config)

    for epoch in range(1, EPOCHS + 1):

        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            predictions = model(X_batch)

            loss = criterion(predictions, y_batch)

            loss.backward()
            optimizer.step()

            train_loss += (
                loss.item() * X_batch.size(0)
            )

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()

        all_predictions = []
        all_actual = []

        with torch.no_grad():

            for X_batch, y_batch in val_loader:

                predictions = model(
                    X_batch.to(device)
                )

                all_predictions.append(
                    predictions.cpu().numpy()
                )

                all_actual.append(
                    y_batch.numpy()
                )

        predictions = np.concatenate(
            all_predictions
        ) * std + mean

        actual = np.concatenate(
            all_actual
        ) * std + mean

        predictions = np.maximum(predictions, 0)

        mae = mean_absolute_error(
            actual.ravel(), predictions.ravel()
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual.ravel(), predictions.ravel()
            )
        )

        r2 = r2_score(
            actual.ravel(), predictions.ravel()
        )

        record = {
            "model": config["name"],
            "epoch": epoch,
            "mae": float(mae),
            "rmse": float(rmse),
            "r2": float(r2)
        }

        history.append({
            **record,
            "train_loss": train_loss,
            "loss_function": config["loss"]
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Loss: {train_loss:.6f} | "
            f"MAE: {mae:.6f} | "
            f"RMSE: {rmse:.6f} | "
            f"R2: {r2:.6f}",
            flush=True
        )

        # Track best epoch for this configuration
        if mae < local_best:

            local_best = mae
            local_result = record
            no_improvement = 0

        else:

            no_improvement += 1

        # Compare against all configurations
        if mae < best_mae:

            best_mae = mae
            best_model = config["name"]

            torch.save({
                "model_state_dict": {
                    name: value.detach().cpu()
                    for name, value
                    in model.state_dict().items()
                },
                "mean": mean,
                "std": std,
                "epoch": epoch,
                "validation_mae": float(mae),
                "validation_rmse": float(rmse),
                "validation_r2": float(r2),
                "configuration": config
            }, BEST_PATH)

            print("New overall best model saved.")

        # Early stopping
        if no_improvement >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    results.append(local_result)


results_df = pd.DataFrame(results)

results_df = results_df.sort_values("mae")

results_df.to_csv(
    REPORT_DIR / "tuning_results.csv",
    index=False
)

pd.DataFrame(history).to_csv(
    REPORT_DIR / "tuning_history.csv",
    index=False
)

print("\nFINAL CNN COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nBest model:", best_model)
print(f"Best validation MAE: {best_mae:.6f}")
print("Selected model saved to:", BEST_PATH)

print("\nCNN hyperparameter tuning completed.")