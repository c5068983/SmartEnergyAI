from pathlib import Path
import time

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


# Configuration
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
SEED = 42

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "models/cnn/saved"
REPORT_DIR = BASE_DIR / "reports/cnn"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_cnn.pt"

# Reproducibility
torch.manual_seed(SEED)
np.random.seed(SEED)

# Select training device
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Load training and validation datasets
train_loader, val_loader, mean, std = (
    create_dataloaders(BATCH_SIZE)
)

# Initialise CNN
model = EnergyCNN().to(device)

# Loss function
criterion = nn.MSELoss()

# Optimiser
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_mae = float("inf")
best_epoch = 0

history = []

print("CNN TRAINING")
print("=" * 70)

print("Device:", device)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Training samples:", len(train_loader.dataset))
print("Validation samples:", len(val_loader.dataset))

start_time = time.time()

# Main training loop
for epoch in range(1, EPOCHS + 1):

    epoch_start = time.time()

    # -------------------------
    # TRAINING
    # -------------------------

    model.train()

    train_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        predictions = model(X_batch)

        # Calculate loss
        loss = criterion(predictions, y_batch)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        train_loss += (
            loss.item() * X_batch.size(0)
        )

    train_loss /= len(train_loader.dataset)

    # -------------------------
    # VALIDATION
    # -------------------------

    model.eval()

    val_loss = 0.0

    all_predictions = []
    all_actual = []

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch)

            loss = criterion(
                predictions, y_batch
            )

            val_loss += (
                loss.item() * X_batch.size(0)
            )

            all_predictions.append(
                predictions.cpu().numpy()
            )

            all_actual.append(
                y_batch.cpu().numpy()
            )

    val_loss /= len(val_loader.dataset)

    predictions = np.concatenate(
        all_predictions, axis=0
    )

    actual = np.concatenate(
        all_actual, axis=0
    )

    # Reverse normalisation
    predictions = predictions * std + mean
    actual = actual * std + mean

    # Electricity consumption cannot be negative
    predictions = np.maximum(predictions, 0)

    # Calculate validation metrics
    mae = mean_absolute_error(
        actual.ravel(),
        predictions.ravel()
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual.ravel(),
            predictions.ravel()
        )
    )

    r2 = r2_score(
        actual.ravel(),
        predictions.ravel()
    )

    epoch_time = time.time() - epoch_start

    # Record training history
    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "epoch_time": epoch_time
    })

    # Save best model based on validation MAE
    improved = mae < best_mae

    if improved:

        best_mae = mae
        best_epoch = epoch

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
            "validation_r2": float(r2)
        }, MODEL_PATH)

    status = " - Best model saved" if improved else ""

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"MAE: {mae:.6f} | "
        f"RMSE: {rmse:.6f} | "
        f"R2: {r2:.6f} | "
        f"Time: {epoch_time:.2f}s"
        f"{status}",
        flush=True
    )

# Save complete training history
history_df = pd.DataFrame(history)

history_df.to_csv(
    REPORT_DIR / "training_history.csv",
    index=False
)

total_time = time.time() - start_time

best_result = history_df.loc[
    history_df["mae"].idxmin()
]

print("\nCNN TRAINING COMPLETED")
print("=" * 70)

print("Best epoch:", best_epoch)
print(f"Best validation MAE: {best_mae:.6f}")
print(f"Best validation RMSE: {best_result['rmse']:.6f}")
print(f"Best validation R2: {best_result['r2']:.6f}")
print(f"Total training time: {total_time:.2f} seconds")

print("\nModel saved to:", MODEL_PATH)
print("Training history saved to:", REPORT_DIR)