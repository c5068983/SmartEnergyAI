from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = ROOT / "data/splits/forecast_windows"
CLASSIFICATION = ROOT / "data/splits/classification"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

# Load test windows
with np.load(WINDOWS / "test_windows.npz") as data:
    X = data["X"]
    y = data["y"]
    ids = data["household_id"]
    dates = data["forecast_start"]

households = pd.read_csv(
    ROOT / "data/processed/selected_households.csv"
)

tariff_map = households.set_index(
    "household_id"
)["tariff_type"]

tariffs = pd.Series(ids.astype(str)).map(
    tariff_map
).to_numpy()

assert not pd.isna(tariffs).any()

groups = {
    "All Households": np.ones(len(ids), dtype=bool),
    "Standard": tariffs == "Std",
    "Time-of-Use": tariffs == "ToU"
}

# CNN evaluation
with np.load(WINDOWS / "cnn_test_predictions.npz") as data:
    cnn_predictions = data["predictions"]

    assert np.array_equal(
        data["household_id"], ids
    )

    assert np.array_equal(
        data["forecast_start"], dates
    )

assert cnn_predictions.shape == y.shape
assert np.isfinite(cnn_predictions).all()

cnn_results = []

for name, mask in groups.items():

    actual = y[mask].ravel()
    predicted = cnn_predictions[mask].ravel()

    mae = mean_absolute_error(actual, predicted)

    baseline = mean_absolute_error(
        actual, X[mask].ravel()
    )

    cnn_results.append({
        "group": name,
        "households": len(np.unique(ids[mask])),
        "windows": int(mask.sum()),
        "MAE": mae,
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "baseline_MAE": baseline,
        "improvement_pct": (
            (baseline - mae) / baseline * 100
        )
    })

cnn_report = pd.DataFrame(cnn_results)

print("\nCNN TARIFF EVALUATION")
print(cnn_report.round(6).to_string(index=False))

cnn_report.to_csv(
    REPORTS / "cnn_tariff_evaluation.csv",
    index=False
)

# Gradient Boosting evaluation
with np.load(
    CLASSIFICATION / "test_classification.npz"
) as data:

    features = data["X"]
    labels = data["y"].ravel()

    assert np.array_equal(
        data["household_id"], ids
    )

    assert np.array_equal(
        data["forecast_start"], dates
    )

assert len(labels) == len(ids) * 48
assert len(features) == len(labels)

bundle = joblib.load(
    ROOT / "models/classification/saved/"
    "best_gradient_boosting_classifier.joblib"
)

estimators = [
    value for value in bundle.values()
    if hasattr(value, "predict")
    and hasattr(value, "classes_")
]

assert len(estimators) == 1

classifier = estimators[0]
predictions = classifier.predict(features)

metadata = json.loads(
    (CLASSIFICATION / "classification_metadata.json")
    .read_text()
)

baseline = np.searchsorted(
    [
        metadata["lower_threshold_kwh"],
        metadata["upper_threshold_kwh"]
    ],
    X,
    side="right"
).ravel()

results = []

for name, mask in groups.items():

    interval_mask = np.repeat(mask, 48)

    actual = labels[interval_mask]
    predicted = predictions[interval_mask]

    results.append({
        "group": name,
        "households": len(np.unique(ids[mask])),
        "samples": len(actual),
        "accuracy": accuracy_score(actual, predicted),
        "macro_precision": precision_score(
            actual, predicted,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            actual, predicted,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            actual, predicted,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "high_recall": recall_score(
            actual, predicted,
            labels=[2],
            average=None,
            zero_division=0
        )[0],
        "baseline_accuracy": accuracy_score(
            actual, baseline[interval_mask]
        )
    })

classification_report = pd.DataFrame(results)

print("\nGRADIENT BOOSTING TARIFF EVALUATION")
print(
    classification_report.round(6)
    .to_string(index=False)
)

classification_report.to_csv(
    REPORTS / "classification_tariff_evaluation.csv",
    index=False
)

print("\nTariff evaluation completed successfully.")
