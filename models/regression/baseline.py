from pathlib import Path
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR / "data/splits/forecast_windows"
)

print("BASELINE FORECASTING REPORT")
print("=" * 60)

for split in ["train", "validation"]:

    with np.load(
        DATA_DIR / f"{split}_windows.npz"
    ) as data:

        X = data["X"]
        y = data["y"]

    # Previous-day consumption as prediction
    predictions = X.copy()

    # Calculate evaluation metrics
    mae = mean_absolute_error(
        y.ravel(), predictions.ravel()
    )

    rmse = np.sqrt(
        mean_squared_error(
            y.ravel(), predictions.ravel()
        )
    )

    r2 = r2_score(
        y.ravel(), predictions.ravel()
    )

    print(f"\n{split.upper()} RESULTS")
    print("-" * 40)

    print("Input shape:", X.shape)
    print("Target shape:", y.shape)

    print(f"MAE:  {mae:.6f} kWh")
    print(f"RMSE: {rmse:.6f} kWh")
    print(f"R2:   {r2:.6f}")

print("\nBaseline evaluation completed.")