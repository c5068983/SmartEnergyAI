import json
import logging
import os

from pathlib import Path

import models.cnn.predict_cnn as cnn
import models.regression.predict_regression as regression
import models.classification.predict_classification as classification


logger = logging.getLogger(__name__)


def find_artifact(directory, filename):

    matches = list(directory.rglob(filename))

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one artifact: {filename}"
        )

    return matches[0]


# ==================================================
# 1. INITIALISE THE TRAINED MODELS
# ==================================================

def init():

    model_dir = Path(os.environ["AZUREML_MODEL_DIR"])

    cnn.MODEL_PATH = find_artifact(
        model_dir,
        "best_tuned_cnn.pt"
    )

    regression.MODEL_PATH = find_artifact(
        model_dir,
        "best_random_forest.joblib"
    )

    classification.MODEL_PATH = find_artifact(
        model_dir,
        "best_gradient_boosting_classifier.joblib"
    )

    cnn.load_model()
    regression.load_model()
    classification.load_model()

    logger.info(
        "SmartEnergyAI models loaded successfully."
    )


# ==================================================
# 2. PROCESS AN INFERENCE REQUEST
# ==================================================

def run(raw_data):

    if isinstance(raw_data, str):
        data = json.loads(raw_data)
    else:
        data = raw_data

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")

    model = data.get("model")
    history = data.get("history")

    if (
        not isinstance(history, list)
        or len(history) != 48
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            for value in history
        )
    ):
        raise ValueError(
            "Exactly 48 numerical history readings are required."
        )

    if model == "cnn":

        return {
            "model": model,
            "predictions": cnn.predict_consumption(history)
        }

    if model == "random_forest":

        return {
            "model": model,
            "predictions": regression.predict_consumption(history)
        }

    if model == "gradient_boosting":

        forecast_start = data.get("forecast_start")

        if not isinstance(forecast_start, str):
            raise ValueError(
                "Classification requires a forecast_start timestamp."
            )

        return classification.predict_classification(
            history,
            forecast_start
        )

    raise ValueError("Unsupported inference model.")