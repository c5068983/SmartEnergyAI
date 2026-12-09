from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import sklearn

from models.classification.prepare_classification import (
    create_features,
    FEATURE_NAMES,
    CLASS_NAMES
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT_DIR
    / "models/classification/saved"
    / "best_gradient_boosting_classifier.joblib"
)

WINDOW_SIZE = 48


# ==================================================
# 2. LOAD TRAINED CLASSIFIER
# ==================================================

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained classification model not found."
        )

    # Load only trusted locally generated model files.
    bundle = joblib.load(MODEL_PATH)

    if bundle["scikit_learn_version"] != sklearn.__version__:

        raise ValueError(
            "Scikit-learn version mismatch. "
            "Retrain the classifier in this environment."
        )

    metadata = bundle["metadata"]

    if metadata["feature_names"] != FEATURE_NAMES:

        raise ValueError(
            "Classification feature definitions differ."
        )

    if metadata["class_names"] != CLASS_NAMES:

        raise ValueError(
            "Classification class definitions differ."
        )

    if not np.array_equal(
        bundle["model"].classes_,
        np.array([0, 1, 2])
    ):

        raise ValueError("Unexpected model classes.")

    return bundle


# ==================================================
# 3. VALIDATE INPUT
# ==================================================

def validate_input(history, forecast_start):

    history = np.asarray(
        history,
        dtype=np.float32
    )

    if history.shape != (WINDOW_SIZE,):

        raise ValueError(
            "Exactly 48 historical readings are required."
        )

    if not np.isfinite(history).all():

        raise ValueError(
            "History contains invalid consumption values."
        )

    if np.any(history < 0):

        raise ValueError(
            "Consumption cannot be negative."
        )

    forecast_start = np.datetime64(
        forecast_start,
        "us"
    )

    if np.isnat(forecast_start):

        raise ValueError(
            "Invalid forecast timestamp."
        )

    if (
        forecast_start.astype("datetime64[D]")
        != forecast_start
    ):

        raise ValueError(
            "Forecast must start at midnight GMT."
        )

    return history, forecast_start


# ==================================================
# 4. PREDICT CONSUMPTION CATEGORIES
# ==================================================

def predict_classification(
    history,
    forecast_start
):

    history, forecast_start = validate_input(
        history,
        forecast_start
    )

    bundle = load_model()

    model = bundle["model"]

    metadata = bundle["metadata"]

    # Reuse identical feature engineering
    # from the classification training pipeline.
    features = create_features(

        history.reshape(1, WINDOW_SIZE),

        np.array([forecast_start])

    )

    predictions = model.predict(features)

    probabilities = model.predict_proba(features)

    intervals = []

    for index in range(WINDOW_SIZE):

        class_id = int(predictions[index])

        hour = index // 2

        minute = (index % 2) * 30

        intervals.append({

            "interval": index,

            "time": f"{hour:02d}:{minute:02d}",

            "class_id": class_id,

            "category": CLASS_NAMES[class_id],

            "confidence": float(
                probabilities[index, class_id]
            ),

            "probabilities": {

                name: float(probabilities[index, i])

                for i, name in enumerate(CLASS_NAMES)

            }

        })

    # Summarise the predicted categories
    distribution = {

        name: int(np.sum(predictions == i))

        for i, name in enumerate(CLASS_NAMES)

    }

    return {

        "status": "success",

        "model": "gradient_boosting",

        "model_name": bundle["model_name"],

        "selected_configuration": (
            bundle["selected_configuration"]
        ),

        "forecast_start": str(forecast_start),

        "forecast_horizon_hours": 24,

        "interval_minutes": 30,

        "number_of_predictions": WINDOW_SIZE,

        "time_zone": "GMT",

        "class_thresholds": {

            "lower_threshold_kwh": metadata[
                "lower_threshold_kwh"
            ],

            "upper_threshold_kwh": metadata[
                "upper_threshold_kwh"
            ]

        },

        "predictions": predictions.tolist(),

        "categories": [

            CLASS_NAMES[int(label)]

            for label in predictions

        ],

        "class_distribution": distribution,

        "high_consumption_times": [

            interval["time"]

            for interval in intervals

            if interval["category"] == "HIGH"

        ],

        "intervals": intervals

    }


# ==================================================
# 5. LOCAL TEST
# ==================================================

if __name__ == "__main__":

    from models.classification.prepare_classification import (
        load_windows,
        create_labels
    )

    print("SMARTENERGYAI CLASSIFICATION PREDICTION")

    print("=" * 70)

    X, y, household_ids, forecast_starts = (
        load_windows("test")
    )

    history = X[0]

    actual_energy = y[0]

    forecast_start = forecast_starts[0]

    result = predict_classification(
        history,
        forecast_start
    )

    thresholds = result["class_thresholds"]

    actual_labels = create_labels(

        actual_energy,

        thresholds["lower_threshold_kwh"],

        thresholds["upper_threshold_kwh"]

    )

    print("\nHOUSEHOLD INFORMATION")

    print("-" * 70)

    print("Household:", household_ids[0])

    print("Forecast start:", result["forecast_start"])

    print("Model:", result["model_name"])

    print(
        "Selected configuration:",
        result["selected_configuration"]
    )

    print("\nPREDICTED CLASSIFICATION")

    print("-" * 70)

    print(

        f"{'Time':<10}"

        f"{'Predicted':<12}"

        f"{'Actual':<12}"

        f"{'Confidence':<12}"

        f"{'Correct':<10}"

    )

    for index, interval in enumerate(
        result["intervals"]
    ):

        predicted = interval["category"]

        actual = CLASS_NAMES[
            int(actual_labels[index])
        ]

        correct = predicted == actual

        print(

            f"{interval['time']:<10}"

            f"{predicted:<12}"

            f"{actual:<12}"

            f"{interval['confidence']:<12.4f}"

            f"{str(correct):<10}"

        )

    print("\nCLASS DISTRIBUTION")

    print("-" * 70)

    for name, count in result[
        "class_distribution"
    ].items():

        print(f"{name}: {count} intervals")

    print("\nHIGH CONSUMPTION TIMES")

    print("-" * 70)

    print(result["high_consumption_times"])

    accuracy = np.mean(

        np.array(result["predictions"])
        == actual_labels

    )

    print(
        f"\nSelected daily window accuracy: "
        f"{accuracy:.2%}"
    )

    # Verify prediction response
    assert len(result["predictions"]) == 48

    assert len(result["intervals"]) == 48

    assert sum(
        result["class_distribution"].values()
    ) == 48

    for interval in result["intervals"]:

        assert np.isclose(

            sum(interval["probabilities"].values()),

            1.0

        )

    print("\nAll prediction assertions passed.")

    print("\nClassification prediction completed.")