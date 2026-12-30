"""Shared classification features and prediction."""

from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import sklearn
import json
from pathlib import Path
import numpy as np

# 1. PATH CONFIGURATION
ROOT_DIR = Path(__file__).resolve().parents[2]
WINDOW_DIR = ROOT_DIR / "data/splits/forecast_windows"
OUTPUT_DIR = ROOT_DIR / "data/splits/classification"
WINDOW_SIZE = 48
CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]
FEATURE_NAMES = [
    "previous_day_same_interval",
    "previous_day_preceding_interval",
    "previous_day_following_interval",
    "previous_day_mean",
    "previous_day_std",
    "previous_day_maximum",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]


# 2. LOAD FORECAST WINDOWS
def load_windows(split):
    file_path = WINDOW_DIR / f"{split}_windows.npz"
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    with np.load(file_path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.float32)
        household_ids = data["household_id"]
        forecast_starts = data["forecast_start"]
    if X.ndim != 2 or X.shape[1] != WINDOW_SIZE:
        raise ValueError("Invalid input window shape.")
    if X.shape != y.shape:
        raise ValueError("Input and target shapes differ.")
    if len(X) == 0:
        raise ValueError("Dataset is empty.")
    if not np.isfinite(X).all():
        raise ValueError("Invalid input values.")
    if not np.isfinite(y).all():
        raise ValueError("Invalid target values.")
    if np.any(X < 0) or np.any(y < 0):
        raise ValueError("Negative consumption detected.")
    if not (len(X) == len(household_ids) == len(forecast_starts)):
        raise ValueError("Metadata length mismatch.")
    return X, y, household_ids, forecast_starts


# 3. CALCULATE TRAINING CLASS THRESHOLDS
def calculate_thresholds(y_train):
    lower, upper = np.quantile(y_train, [1 / 3, 2 / 3])
    if lower >= upper:
        raise ValueError("Class thresholds must be distinct.")
    return float(lower), float(upper)


# 4. CONVERT CONSUMPTION INTO CLASSES
def create_labels(consumption, lower, upper):
    labels = np.searchsorted([lower, upper], consumption, side="right")
    return labels.astype(np.int8)


# 5. CREATE CLASSIFICATION FEATURES
def create_features(history, forecast_starts):
    history = np.asarray(history, dtype=np.float32)
    if history.ndim != 2 or history.shape[1] != WINDOW_SIZE:
        raise ValueError("History must have shape (n, 48).")
    if not np.isfinite(history).all():
        raise ValueError("Invalid consumption history.")
    if np.any(history < 0):
        raise ValueError("Negative consumption history.")
    forecast_starts = np.asarray(forecast_starts, dtype="datetime64[us]")
    if forecast_starts.shape != (len(history),):
        raise ValueError("Timestamp shape mismatch.")
    if np.isnat(forecast_starts).any():
        raise ValueError("Invalid forecast timestamps.")
    number_of_windows = len(history)
    features = np.empty((number_of_windows, WINDOW_SIZE, len(FEATURE_NAMES)), dtype=np.float32)
    # Previous day's corresponding interval
    features[:, :, 0] = history
    # Adjacent historical intervals
    preceding = np.maximum(np.arange(WINDOW_SIZE) - 1, 0)
    following = np.minimum(np.arange(WINDOW_SIZE) + 1, WINDOW_SIZE - 1)
    features[:, :, 1] = history[:, preceding]
    features[:, :, 2] = history[:, following]
    # Previous-day summary statistics
    features[:, :, 3] = np.mean(history, axis=1, keepdims=True)
    features[:, :, 4] = np.std(history, axis=1, keepdims=True)
    features[:, :, 5] = np.max(history, axis=1, keepdims=True)
    # Known future calendar information
    timestamps = forecast_starts[:, None] + np.arange(WINDOW_SIZE)[None, :] * np.timedelta64(30, "m")
    minutes = timestamps.astype("datetime64[m]").astype(np.int64) % 1440
    # Cyclical time encoding
    features[:, :, 6] = np.sin(2 * np.pi * minutes / 1440)
    features[:, :, 7] = np.cos(2 * np.pi * minutes / 1440)
    # Monday = 0, Sunday = 6
    days = timestamps.astype("datetime64[D]").astype(np.int64)
    weekdays = (days + 3) % 7
    features[:, :, 8] = np.sin(2 * np.pi * weekdays / 7)
    features[:, :, 9] = np.cos(2 * np.pi * weekdays / 7)
    return features.reshape(-1, len(FEATURE_NAMES))


# 6. PREPARE CLASSIFICATION DATASET
def prepare_dataset(split, lower, upper):
    X, y, household_ids, forecast_starts = load_windows(split)
    features = create_features(X, forecast_starts)
    labels = create_labels(y, lower, upper).reshape(-1)
    assert len(features) == len(labels)
    output_path = OUTPUT_DIR / f"{split}_classification.npz"
    np.savez_compressed(output_path, X=features, y=labels, household_id=household_ids, forecast_start=forecast_starts)
    for class_id, class_name in enumerate(CLASS_NAMES):
        count = int(np.sum(labels == class_id))
        percentage = count / len(labels) * 100


# 7. MAIN EXECUTION
def prepare_classification():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Calculate thresholds exclusively from training targets
    _, y_train, _, _ = load_windows("train")
    lower, upper = calculate_thresholds(y_train)
    # Save reusable classification metadata
    metadata = {
        "lower_threshold_kwh": lower,
        "upper_threshold_kwh": upper,
        "class_names": CLASS_NAMES,
        "feature_names": FEATURE_NAMES,
        "number_of_features": len(FEATURE_NAMES),
        "window_size": WINDOW_SIZE,
        "interval_minutes": 30,
        "threshold_source": "training_targets",
        "threshold_quantiles": [1 / 3, 2 / 3],
        "time_zone": "GMT",
    }
    metadata_path = OUTPUT_DIR / "classification_metadata.json"
    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)
    # Apply identical thresholds to every dataset
    for split in ["train", "validation", "test"]:
        prepare_dataset(split, lower, upper)


# 1. CONFIGURATION
MODEL_PATH = ROOT_DIR / "models/classification/saved" / "best_gradient_boosting_classifier.joblib"


# 2. LOAD TRAINED CLASSIFIER
@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained classification model not found.")
    # Load only trusted locally generated model files.
    bundle = joblib.load(MODEL_PATH)
    if bundle["scikit_learn_version"] != sklearn.__version__:
        raise ValueError("Scikit-learn version mismatch. Retrain the classifier in this environment.")
    metadata = bundle["metadata"]
    if metadata["feature_names"] != FEATURE_NAMES:
        raise ValueError("Classification feature definitions differ.")
    if metadata["class_names"] != CLASS_NAMES:
        raise ValueError("Classification class definitions differ.")
    if not np.array_equal(bundle["model"].classes_, np.array([0, 1, 2])):
        raise ValueError("Unexpected model classes.")
    return bundle


# 3. VALIDATE INPUT
def validate_input(history, forecast_start):
    history = np.asarray(history, dtype=np.float32)
    if history.shape != (WINDOW_SIZE,):
        raise ValueError("Exactly 48 historical readings are required.")
    if not np.isfinite(history).all():
        raise ValueError("History contains invalid consumption values.")
    if np.any(history < 0):
        raise ValueError("Consumption cannot be negative.")
    forecast_start = np.datetime64(forecast_start, "us")
    if np.isnat(forecast_start):
        raise ValueError("Invalid forecast timestamp.")
    if forecast_start.astype("datetime64[D]") != forecast_start:
        raise ValueError("Forecast must start at midnight GMT.")
    return history, forecast_start


# 4. PREDICT CONSUMPTION CATEGORIES
def predict_classification(history, forecast_start):
    history, forecast_start = validate_input(history, forecast_start)
    bundle = load_model()
    model = bundle["model"]
    metadata = bundle["metadata"]
    # Reuse identical feature engineering
    # from the classification training pipeline.
    features = create_features(history.reshape(1, WINDOW_SIZE), np.array([forecast_start]))
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    intervals = []
    for index in range(WINDOW_SIZE):
        class_id = int(predictions[index])
        hour = index // 2
        minute = (index % 2) * 30
        intervals.append(
            {
                "interval": index,
                "time": f"{hour:02d}:{minute:02d}",
                "class_id": class_id,
                "category": CLASS_NAMES[class_id],
                "confidence": float(probabilities[index, class_id]),
                "probabilities": {name: float(probabilities[index, i]) for i, name in enumerate(CLASS_NAMES)},
            }
        )
    # Summarise the predicted categories
    distribution = {name: int(np.sum(predictions == i)) for i, name in enumerate(CLASS_NAMES)}
    return {
        "status": "success",
        "model": "gradient_boosting",
        "model_name": bundle["model_name"],
        "selected_configuration": (bundle["selected_configuration"]),
        "forecast_start": str(forecast_start),
        "forecast_horizon_hours": 24,
        "interval_minutes": 30,
        "number_of_predictions": WINDOW_SIZE,
        "time_zone": "GMT",
        "class_thresholds": {
            "lower_threshold_kwh": metadata["lower_threshold_kwh"],
            "upper_threshold_kwh": metadata["upper_threshold_kwh"],
        },
        "predictions": predictions.tolist(),
        "categories": [CLASS_NAMES[int(label)] for label in predictions],
        "class_distribution": distribution,
        "high_consumption_times": [interval["time"] for interval in intervals if interval["category"] == "HIGH"],
        "intervals": intervals,
    }


# 5. LOCAL TEST
def validate_prediction():
    """Validate the daily prediction response."""
    X, y, households, starts = load_windows("test")
    result = predict_classification(X[0], starts[0])
    assert len(result["predictions"]) == WINDOW_SIZE
    assert len(result["intervals"]) == WINDOW_SIZE
    assert sum(result["class_distribution"].values()) == WINDOW_SIZE
    for interval in result["intervals"]:
        assert np.isclose(sum(interval["probabilities"].values()), 1.0)
    thresholds = result["class_thresholds"]
    actual = create_labels(
        y[0],
        thresholds["lower_threshold_kwh"],
        thresholds["upper_threshold_kwh"],
    )
    accuracy = np.mean(np.asarray(result["predictions"]) == actual)
    return {"household": str(households[0]), "accuracy": float(accuracy)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "predict"], nargs="?", default="predict")
    if parser.parse_args().stage == "prepare":
        prepare_classification()
    else:
        pass
