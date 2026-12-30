"""Household electricity consumption classification service."""

import json

from models.classification.predict_classification import (
    predict_classification,
    load_model,
)
from services.household_service import get_household_history

MODEL_NAME = "gradient_boosting"
WINDOW_SIZE = 48
CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]
SUPPORTED_SPLITS = ["train", "validation", "test"]


def get_classification_model():
    """Return trained classifier metadata and validation metrics."""
    bundle = load_model()
    metadata = bundle["metadata"]

    return {
        "model": MODEL_NAME,
        "model_name": bundle["model_name"],
        "model_type": "classification",
        "selected_configuration": bundle["selected_configuration"],
        "forecast_horizon_hours": 24,
        "interval_minutes": 30,
        "number_of_predictions": WINDOW_SIZE,
        "number_of_features": metadata["number_of_features"],
        "classes": CLASS_NAMES.copy(),
        "class_thresholds": {
            "lower_threshold_kwh": metadata["lower_threshold_kwh"],
            "upper_threshold_kwh": metadata["upper_threshold_kwh"],
        },
        "validation_metrics": bundle["validation_metrics"],
    }


def classify_consumption(history, forecast_start):
    """Predict consumption categories for the next 48 intervals."""
    result = predict_classification(history, forecast_start)
    distribution = result["class_distribution"]

    # Validate the classifier response before generating summaries.
    if len(result["predictions"]) != WINDOW_SIZE:
        raise ValueError("Classifier must return 48 predictions.")

    if len(result["intervals"]) != WINDOW_SIZE:
        raise ValueError("Classifier must return 48 intervals.")

    if sum(distribution.values()) != WINDOW_SIZE:
        raise ValueError("Invalid predicted class distribution.")

    percentages = {
        category: float(distribution[category] / WINDOW_SIZE * 100)
        for category in CLASS_NAMES
    }

    # Confidence represents predicted probability, not measured accuracy.
    average_confidence = sum(
        interval["confidence"] for interval in result["intervals"]
    ) / WINDOW_SIZE

    result["summary"] = {
        "low_consumption_intervals": distribution["LOW"],
        "medium_consumption_intervals": distribution["MEDIUM"],
        "high_consumption_intervals": distribution["HIGH"],
        "class_distribution_percent": percentages,
        "average_predicted_class_probability": float(average_confidence),
        "dominant_category": max(distribution, key=distribution.get),
        "high_consumption_expected": distribution["HIGH"] > 0,
        "high_consumption_times": result["high_consumption_times"],
    }

    result["classification_note"] = (
        "Consumption categories are relative to training-derived thresholds. "
        "HIGH does not necessarily indicate abnormal or dangerous "
        "electricity consumption."
    )
    return result


def classify_household(household_id, forecast_date, split="test"):
    """Classify household consumption using historical readings only."""
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported dataset split: {split}")

    household_data = get_household_history(household_id, forecast_date, split)
    history = household_data["history"]

    # Avoid using future actual consumption during prediction.
    result = classify_consumption(history, household_data["forecast_start"])

    result.update({
        "household_id": household_id,
        "forecast_date": household_data["forecast_date"],
        "dataset_split": split,
        "previous_day_consumption_kwh": float(sum(history)),
    })
    return result


def main():
    """Verify classification results and JSON compatibility."""
    model_info = get_classification_model()
    result = classify_household("MAC000048", "2013-11-08", "test")

    assert result["status"] == "success"
    assert len(result["predictions"]) == WINDOW_SIZE
    assert len(result["categories"]) == WINDOW_SIZE
    assert len(result["intervals"]) == WINDOW_SIZE
    assert sum(result["class_distribution"].values()) == WINDOW_SIZE
    assert abs(sum(result["summary"]["class_distribution_percent"].values()) - 100) < 1e-6

    # Ensure the complete response can be serialised by Django.
    json.dumps(result, allow_nan=False)

    print("Model:", model_info["model_name"])
    print("Household:", result["household_id"])
    print(json.dumps(result["summary"], indent=2))
    print("All classification service assertions passed.")


if __name__ == "__main__":
    main()
