import json

from models.classification.predict_classification import (
    predict_classification,
    load_model
)

from services.household_service import (
    get_household_history
)


# ==================================================
# 1. CLASSIFICATION CONFIGURATION
# ==================================================

MODEL_NAME = "gradient_boosting"

WINDOW_SIZE = 48

CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]

SUPPORTED_SPLITS = [
    "train",
    "validation",
    "test"
]


# ==================================================
# 2. AVAILABLE CLASSIFICATION MODEL
# ==================================================

def get_classification_model():

    bundle = load_model()

    metadata = bundle["metadata"]

    return {

        "model": MODEL_NAME,

        "model_name": bundle["model_name"],

        "model_type": "classification",

        "selected_configuration": bundle[
            "selected_configuration"
        ],

        "forecast_horizon_hours": 24,

        "interval_minutes": 30,

        "number_of_predictions": WINDOW_SIZE,

        "number_of_features": metadata[
            "number_of_features"
        ],

        "classes": CLASS_NAMES.copy(),

        "class_thresholds": {

            "lower_threshold_kwh": metadata[
                "lower_threshold_kwh"
            ],

            "upper_threshold_kwh": metadata[
                "upper_threshold_kwh"
            ]

        },

        "validation_metrics": bundle[
            "validation_metrics"
        ]

    }


# ==================================================
# 3. CLASSIFY CONSUMPTION FROM HISTORY
# ==================================================

def classify_consumption(
    history,
    forecast_start
):

    result = predict_classification(
        history,
        forecast_start
    )

    # Validate the prediction response
    if len(result["predictions"]) != WINDOW_SIZE:

        raise ValueError(
            "Classifier must return 48 predictions."
        )

    if len(result["intervals"]) != WINDOW_SIZE:

        raise ValueError(
            "Classifier must return 48 intervals."
        )

    if sum(
        result["class_distribution"].values()
    ) != WINDOW_SIZE:

        raise ValueError(
            "Invalid predicted class distribution."
        )

    distribution = result["class_distribution"]

    # Calculate the percentage of each category
    percentages = {

        category: float(
            distribution[category]
            / WINDOW_SIZE * 100
        )

        for category in CLASS_NAMES

    }

    # Average maximum predicted class probability
    average_confidence = sum(

        interval["confidence"]

        for interval in result["intervals"]

    ) / WINDOW_SIZE

    result["summary"] = {

        "low_consumption_intervals": distribution[
            "LOW"
        ],

        "medium_consumption_intervals": distribution[
            "MEDIUM"
        ],

        "high_consumption_intervals": distribution[
            "HIGH"
        ],

        "class_distribution_percent": percentages,

        "average_predicted_class_probability": (
            float(average_confidence)
        ),

        "dominant_category": max(
            distribution,
            key=distribution.get
        ),

        "high_consumption_expected": (
            distribution["HIGH"] > 0
        ),

        "high_consumption_times": result[
            "high_consumption_times"
        ]

    }

    result["classification_note"] = (

        "Consumption categories are relative to "
        "training-derived thresholds. HIGH does "
        "not necessarily indicate abnormal or "
        "dangerous electricity consumption."

    )

    return result


# ==================================================
# 4. CLASSIFY A SELECTED HOUSEHOLD
# ==================================================

def classify_household(
    household_id,
    forecast_date,
    split="test"
):

    if split not in SUPPORTED_SPLITS:

        raise ValueError(
            f"Unsupported dataset split: {split}"
        )

    # Retrieve historical consumption only.
    household_data = get_household_history(
        household_id,
        forecast_date,
        split
    )

    history = household_data["history"]

    forecast_start = household_data[
        "forecast_start"
    ]

    # Execute trained classifier
    result = classify_consumption(
        history,
        forecast_start
    )

    # Attach household information
    result["household_id"] = household_id

    result["forecast_date"] = household_data[
        "forecast_date"
    ]

    result["dataset_split"] = split

    result["previous_day_consumption_kwh"] = (
        float(sum(history))
    )

    return result


# ==================================================
# 5. LOCAL SERVICE VERIFICATION
# ==================================================

def main():

    print("SMARTENERGYAI CLASSIFICATION SERVICE")

    print("=" * 70)

    # Display trained model information
    model_info = get_classification_model()

    print("\nCLASSIFICATION MODEL")

    print("-" * 70)

    print(
        json.dumps(
            model_info,
            indent=4
        )
    )

    # Reproduce the previously verified household
    result = classify_household(

        household_id="MAC000048",

        forecast_date="2013-11-08",

        split="test"

    )

    print("\nHOUSEHOLD INFORMATION")

    print("-" * 70)

    print("Household:", result["household_id"])

    print("Forecast date:", result["forecast_date"])

    print("Dataset split:", result["dataset_split"])

    print(

        "Previous-day consumption:",

        result["previous_day_consumption_kwh"],

        "kWh"

    )

    print("\nCLASSIFICATION SUMMARY")

    print("-" * 70)

    print(
        json.dumps(
            result["summary"],
            indent=4
        )
    )

    print("\nFIRST FIVE INTERVALS")

    print("-" * 70)

    print(
        json.dumps(
            result["intervals"][:5],
            indent=4
        )
    )

    # Verify expected response structure
    assert result["status"] == "success"

    assert len(result["predictions"]) == 48

    assert len(result["categories"]) == 48

    assert len(result["intervals"]) == 48

    assert sum(
        result["class_distribution"].values()
    ) == 48

    assert abs(

        sum(
            result["summary"][
                "class_distribution_percent"
            ].values()
        ) - 100

    ) < 1e-6

    # Confirm response can be consumed by Django
    json.dumps(result, allow_nan=False)

    print("\nAll classification service assertions passed.")

    print("\nClassification service completed successfully.")


if __name__ == "__main__":

    main()