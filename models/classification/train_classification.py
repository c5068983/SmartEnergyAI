import json
import time
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data/splits/classification"

MODEL_DIR = ROOT_DIR / "models/classification/saved"

REPORT_DIR = ROOT_DIR / "reports/classification"

MODEL_PATH = MODEL_DIR / "gradient_boosting_classifier.joblib"

RANDOM_STATE = 42

CLASS_LABELS = [0, 1, 2]


# ==================================================
# 2. MODEL CONFIGURATION
# ==================================================

MODEL_PARAMETERS = {
    "learning_rate": 0.1,
    "max_iter": 100,
    "max_leaf_nodes": 31,
    "max_depth": None,
    "min_samples_leaf": 20,
    "l2_regularization": 0.1,
    "max_bins": 255,
    "early_stopping": False,
    "random_state": RANDOM_STATE,
    "verbose": 1
}


# ==================================================
# 3. LOAD CLASSIFICATION METADATA
# ==================================================

def load_metadata():

    metadata_path = (
        DATA_DIR / "classification_metadata.json"
    )

    with open(metadata_path, "r") as file:

        return json.load(file)


# ==================================================
# 4. LOAD PREPARED DATASET
# ==================================================

def load_dataset(split, number_of_features):

    file_path = (
        DATA_DIR / f"{split}_classification.npz"
    )

    if not file_path.exists():

        raise FileNotFoundError(file_path)

    with np.load(file_path, allow_pickle=False) as data:

        X = data["X"].astype(np.float32)

        y = data["y"].astype(np.int8)

    if X.ndim != 2:

        raise ValueError("Features must be two-dimensional.")

    if X.shape[1] != number_of_features:

        raise ValueError("Incorrect number of features.")

    if y.shape != (len(X),):

        raise ValueError("Feature and target shapes differ.")

    if len(X) == 0:

        raise ValueError("Dataset is empty.")

    if not np.isfinite(X).all():

        raise ValueError("Invalid feature values detected.")

    if not np.isin(y, CLASS_LABELS).all():

        raise ValueError("Invalid classification labels.")

    return X, y


# ==================================================
# 5. CREATE GRADIENT BOOSTING MODEL
# ==================================================

def create_model():

    return HistGradientBoostingClassifier(
        **MODEL_PARAMETERS
    )


# ==================================================
# 6. CALCULATE EVALUATION METRICS
# ==================================================

def calculate_metrics(actual, predicted):

    return {

        "accuracy": float(
            accuracy_score(actual, predicted)
        ),

        "macro_precision": float(
            precision_score(
                actual,
                predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                actual,
                predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                actual,
                predicted,
                labels=CLASS_LABELS,
                average="weighted",
                zero_division=0
            )
        )

    }


# ==================================================
# 7. TRAIN CLASSIFICATION MODEL
# ==================================================

def train_model(X_train, y_train):

    model = create_model()

    print("\nTRAINING GRADIENT BOOSTING CLASSIFIER")

    print("=" * 70)

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print("\nModel training completed.")

    print(
        f"Training time: {training_time:.2f} seconds"
    )

    return model, training_time


# ==================================================
# 8. VALIDATION EVALUATION
# ==================================================

def evaluate_validation(
    model,
    X_validation,
    y_validation,
    class_names
):

    start_time = time.perf_counter()

    predictions = model.predict(
        X_validation
    )

    prediction_time = (
        time.perf_counter() - start_time
    )

    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    print("\nVALIDATION PERFORMANCE")

    print("=" * 70)

    for name, value in metrics.items():

        print(f"{name}: {value:.6f}")

    print(
        f"\nPrediction time: "
        f"{prediction_time:.4f} seconds"
    )

    print("\nCLASSIFICATION REPORT")

    print("-" * 70)

    print(
        classification_report(
            y_validation,
            predictions,
            labels=CLASS_LABELS,
            target_names=class_names,
            digits=4,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=CLASS_LABELS
    )

    print("\nCONFUSION MATRIX")

    print("-" * 70)

    print(matrix)

    return (
        metrics,
        matrix,
        prediction_time
    )


# ==================================================
# 9. SAVE TRAINED MODEL
# ==================================================

def save_model(
    model,
    metadata,
    metrics,
    training_time
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_bundle = {

        "model": model,

        "model_name": (
            "Histogram Gradient Boosting Classifier"
        ),

        "model_type": "classification",

        "metadata": metadata,

        "parameters": MODEL_PARAMETERS,

        "validation_metrics": metrics,

        "training_time_seconds": training_time

    }

    joblib.dump(
        model_bundle,
        MODEL_PATH,
        compress=3
    )

    print("\nMODEL SAVED")

    print("-" * 70)

    print(MODEL_PATH)

    print(
        f"Model size: "
        f"{MODEL_PATH.stat().st_size / 1024 ** 2:.4f} MB"
    )


# ==================================================
# 10. SAVE VALIDATION RESULTS
# ==================================================

def save_results(
    metrics,
    matrix,
    training_time,
    prediction_time,
    X_train,
    X_validation
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {

        "model": (
            "Histogram Gradient Boosting Classifier"
        ),

        "parameters": MODEL_PARAMETERS,

        "training_samples": len(X_train),

        "validation_samples": len(X_validation),

        "number_of_features": X_train.shape[1],

        "training_time_seconds": training_time,

        "validation_prediction_time_seconds": (
            prediction_time
        ),

        "validation_metrics": metrics,

        "validation_confusion_matrix": (
            matrix.tolist()
        )

    }

    output_path = (
        REPORT_DIR / "initial_validation_results.json"
    )

    with open(output_path, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nValidation results saved:")

    print(output_path)


# ==================================================
# 11. MAIN EXECUTION
# ==================================================

def main():

    print("SMARTENERGYAI GRADIENT BOOSTING CLASSIFICATION")

    print("=" * 70)

    metadata = load_metadata()

    number_of_features = metadata[
        "number_of_features"
    ]

    class_names = metadata["class_names"]

    X_train, y_train = load_dataset(
        "train",
        number_of_features
    )

    X_validation, y_validation = load_dataset(
        "validation",
        number_of_features
    )

    if set(np.unique(y_train)) != set(CLASS_LABELS):

        raise ValueError(
            "Training data must contain all three classes."
        )

    print("\nDATASET INFORMATION")

    print("-" * 70)

    print("Training features:", X_train.shape)

    print("Training targets:", y_train.shape)

    print("Validation features:", X_validation.shape)

    print("Validation targets:", y_validation.shape)

    print("Classes:", class_names)

    print(
        "Lower threshold:",
        metadata["lower_threshold_kwh"]
    )

    print(
        "Upper threshold:",
        metadata["upper_threshold_kwh"]
    )

    print("\nMODEL PARAMETERS")

    print("-" * 70)

    for name, value in MODEL_PARAMETERS.items():

        print(f"{name}: {value}")

    model, training_time = train_model(
        X_train,
        y_train
    )

    metrics, matrix, prediction_time = (
        evaluate_validation(
            model,
            X_validation,
            y_validation,
            class_names
        )
    )

    save_model(
        model,
        metadata,
        metrics,
        training_time
    )

    save_results(
        metrics,
        matrix,
        training_time,
        prediction_time,
        X_train,
        X_validation
    )

    print("\nClassification training completed successfully.")


if __name__ == "__main__":

    main()