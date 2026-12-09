import csv
import json
import sys
import time

import joblib
import numpy as np
import sklearn

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    recall_score
)

from models.classification.train_classification import (
    MODEL_DIR,
    REPORT_DIR,
    MODEL_PARAMETERS,
    CLASS_LABELS,
    load_metadata,
    load_dataset,
    calculate_metrics
)


# ==================================================
# 1. OUTPUT CONFIGURATION
# ==================================================

BEST_MODEL_PATH = (
    MODEL_DIR / "best_gradient_boosting_classifier.joblib"
)

TUNING_CSV_PATH = REPORT_DIR / "tuning_results.csv"

TUNING_JSON_PATH = REPORT_DIR / "tuning_results.json"


# ==================================================
# 2. HYPERPARAMETER CONFIGURATIONS
# ==================================================

CONFIGURATIONS = [

    {
        "name": "Model 1",
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1
    },

    {
        "name": "Model 2",
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 0.5
    },

    {
        "name": "Model 3",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 30,
        "l2_regularization": 0.5
    },

    {
        "name": "Model 4",
        "learning_rate": 0.03,
        "max_iter": 400,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 50,
        "l2_regularization": 1.0
    }

]


# ==================================================
# 3. TRAIN AND EVALUATE CONFIGURATION
# ==================================================

def evaluate_configuration(
    configuration,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    model_name = configuration["name"]

    parameters = MODEL_PARAMETERS.copy()

    parameters.update({
        key: value
        for key, value in configuration.items()
        if key != "name"
    })

    parameters["verbose"] = 0

    print(f"\nTRAINING {model_name.upper()}")
    print("=" * 70)

    for key, value in parameters.items():

        print(f"{key}: {value}")

    model = HistGradientBoostingClassifier(
        **parameters
    )

    # Train model
    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    # Validation predictions
    start_time = time.perf_counter()

    predictions = model.predict(
        X_validation
    )

    prediction_time = (
        time.perf_counter() - start_time
    )

    # Overall evaluation metrics
    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    # Recall for individual classes
    class_recall = recall_score(
        y_validation,
        predictions,
        labels=CLASS_LABELS,
        average=None,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=CLASS_LABELS
    )

    result = {

        "model": model_name,

        "learning_rate": parameters["learning_rate"],

        "max_iter": parameters["max_iter"],

        "max_leaf_nodes": parameters["max_leaf_nodes"],

        "min_samples_leaf": parameters["min_samples_leaf"],

        "l2_regularization": parameters["l2_regularization"],

        **metrics,

        "low_recall": float(class_recall[0]),

        "medium_recall": float(class_recall[1]),

        "high_recall": float(class_recall[2]),

        "training_time_seconds": training_time,

        "prediction_time_seconds": prediction_time

    }

    print("\nVALIDATION RESULTS")
    print("-" * 70)

    for key, value in metrics.items():

        print(f"{key}: {value:.6f}")

    print(f"LOW recall: {class_recall[0]:.6f}")

    print(f"MEDIUM recall: {class_recall[1]:.6f}")

    print(f"HIGH recall: {class_recall[2]:.6f}")

    print(
        f"Training time: {training_time:.4f} seconds"
    )

    print(
        f"Prediction time: {prediction_time:.4f} seconds"
    )

    print("\nConfusion matrix:")

    print(matrix)

    return {

        "model": model,

        "parameters": parameters,

        "result": result,

        "confusion_matrix": matrix.tolist()

    }


# ==================================================
# 4. SAVE BEST MODEL
# ==================================================

def save_best_model(best, metadata):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_bundle = {

        "model": best["model"],

        "model_name": (
            "Histogram Gradient Boosting Classifier"
        ),

        "model_type": "classification",

        "selected_configuration": best["result"]["model"],

        "metadata": metadata,

        "parameters": best["parameters"],

        "validation_metrics": {

            key: best["result"][key]

            for key in [

                "accuracy",

                "macro_precision",

                "macro_recall",

                "macro_f1",

                "weighted_f1",

                "high_recall"

            ]

        },

        "training_time_seconds": (
            best["result"]["training_time_seconds"]
        ),

        "selection_metric": "macro_f1",

        "python_version": sys.version,

        "scikit_learn_version": sklearn.__version__,

        "numpy_version": np.__version__

    }

    joblib.dump(
        model_bundle,
        BEST_MODEL_PATH,
        compress=3
    )

    print("\nBEST MODEL SAVED")
    print("-" * 70)

    print(BEST_MODEL_PATH)

    print(
        f"Model size: "
        f"{BEST_MODEL_PATH.stat().st_size / 1024 ** 2:.4f} MB"
    )


# ==================================================
# 5. SAVE TUNING REPORTS
# ==================================================

def save_tuning_results(
    results,
    best,
    confusion_matrices
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save CSV report
    with open(
        TUNING_CSV_PATH,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()

        writer.writerows(results)

    # Save JSON report
    report = {

        "selection_metric": "macro_f1",

        "best_configuration": best["result"]["model"],

        "best_parameters": best["parameters"],

        "best_validation_metrics": best["result"],

        "all_configurations": results,

        "validation_confusion_matrices": (
            confusion_matrices
        ),

        "python_version": sys.version,

        "scikit_learn_version": sklearn.__version__,

        "numpy_version": np.__version__

    }

    with open(TUNING_JSON_PATH, "w") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nTUNING REPORTS SAVED")
    print("-" * 70)

    print(TUNING_CSV_PATH)

    print(TUNING_JSON_PATH)


# ==================================================
# 6. DISPLAY MODEL COMPARISON
# ==================================================

def print_comparison(results):

    print("\nHYPERPARAMETER COMPARISON")
    print("=" * 90)

    print(
        f"{'Model':<12}"
        f"{'Accuracy':<14}"
        f"{'Macro F1':<14}"
        f"{'HIGH Recall':<16}"
        f"{'Training (s)':<16}"
    )

    print("-" * 90)

    for result in results:

        print(
            f"{result['model']:<12}"
            f"{result['accuracy']:<14.6f}"
            f"{result['macro_f1']:<14.6f}"
            f"{result['high_recall']:<16.6f}"
            f"{result['training_time_seconds']:<16.4f}"
        )


# ==================================================
# 7. MAIN EXECUTION
# ==================================================

def main():

    print("SMARTENERGYAI CLASSIFICATION TUNING")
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

    print("\nTraining samples:", len(X_train))

    print("Validation samples:", len(X_validation))

    print("Configurations:", len(CONFIGURATIONS))

    print("Selection metric: Macro F1-score")

    results = []

    confusion_matrices = {}

    best = None

    total_start = time.perf_counter()

    # Train and evaluate each configuration
    for configuration in CONFIGURATIONS:

        evaluation = evaluate_configuration(
            configuration,
            X_train,
            y_train,
            X_validation,
            y_validation
        )

        result = evaluation["result"]

        results.append(result)

        confusion_matrices[result["model"]] = (
            evaluation["confusion_matrix"]
        )

        # Select best model using validation macro F1
        if (
            best is None
            or result["macro_f1"] > best["result"]["macro_f1"]
        ):

            best = evaluation

            print("\nNew best configuration identified.")

    total_time = (
        time.perf_counter() - total_start
    )

    print_comparison(results)

    print("\nBEST CONFIGURATION")
    print("=" * 70)

    print("Selected model:", best["result"]["model"])

    print(
        f"Accuracy: {best['result']['accuracy']:.6f}"
    )

    print(
        f"Macro F1: {best['result']['macro_f1']:.6f}"
    )

    print(
        f"HIGH recall: {best['result']['high_recall']:.6f}"
    )

    # Compare against initial configuration
    initial_f1 = results[0]["macro_f1"]

    best_f1 = best["result"]["macro_f1"]

    improvement = (
        (best_f1 - initial_f1) / initial_f1 * 100
        if initial_f1 > 0
        else 0.0
    )

    print(
        f"Relative macro F1 improvement: {improvement:.4f}%"
    )

    print(
        f"Total tuning time: {total_time:.4f} seconds"
    )

    # Detailed report for selected configuration
    predictions = best["model"].predict(
        X_validation
    )

    print("\nBEST MODEL CLASSIFICATION REPORT")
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

    save_best_model(
        best,
        metadata
    )

    save_tuning_results(
        results,
        best,
        confusion_matrices
    )

    print("\nHyperparameter tuning completed successfully.")


if __name__ == "__main__":

    main()