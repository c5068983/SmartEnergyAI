import json
import importlib
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from services import forecasting_service as service


rf = importlib.import_module(
    "models.regression.predict_regression"
)

cnn = importlib.import_module(
    "models.cnn.predict_cnn"
)


# ==================================================
# 1. SHARED TEST FIXTURES
# ==================================================

@pytest.fixture
def history():

    return np.linspace(
        0.01,
        0.48,
        48,
        dtype=np.float32
    ).tolist()


@pytest.fixture
def expected_predictions():

    return [0.20] * 48


# ==================================================
# 2. PERSISTENCE BASELINE
# ==================================================

def test_persistence_predictions(history):

    result = service.forecast_consumption(
        history,
        model="baseline"
    )

    predictions = result["forecasts"]["baseline"][
        "predictions"
    ]

    np.testing.assert_allclose(
        predictions,
        history,
        atol=1e-7
    )


def test_persistence_zero_consumption():

    result = service.forecast_consumption(
        [0.0] * 48,
        model="baseline"
    )

    predictions = result["forecasts"]["baseline"][
        "predictions"
    ]

    assert predictions == [0.0] * 48


def test_persistence_is_deterministic(history):

    first = service.forecast_consumption(
        history,
        model="baseline"
    )

    second = service.forecast_consumption(
        history,
        model="baseline"
    )

    assert first == second


def test_original_history_not_modified(history):

    original = history.copy()

    service.forecast_consumption(
        history,
        model="baseline"
    )

    assert history == original


# ==================================================
# 3. INPUT VALIDATION ACROSS ALL FORECASTERS
# ==================================================

@pytest.mark.parametrize(
    "predictor",
    [
        service.validate_history,
        rf.predict_consumption,
        cnn.predict_consumption
    ],
    ids=[
        "ForecastingService",
        "RandomForest",
        "CNN"
    ]
)
@pytest.mark.parametrize(
    "invalid_history",
    [
        [],
        [0.10] * 47,
        [0.10] * 49,
        [[0.10] * 48],
        [-0.10] + [0.10] * 47,
        [np.nan] + [0.10] * 47,
        [np.inf] + [0.10] * 47,
        [-np.inf] + [0.10] * 47
    ],
    ids=[
        "empty",
        "too_short",
        "too_long",
        "wrong_dimensions",
        "negative",
        "nan",
        "positive_infinity",
        "negative_infinity"
    ]
)
def test_invalid_forecasting_history(
    predictor,
    invalid_history
):

    with pytest.raises(ValueError):

        predictor(invalid_history)


def test_valid_history(history):

    result = service.validate_history(history)

    values = np.asarray(result)

    assert values.shape == (48,)

    assert np.isfinite(values).all()

    assert np.all(values >= 0)


# ==================================================
# 4. RANDOM FOREST PREDICTION INTERFACE
# ==================================================

def test_random_forest_prediction(
    history,
    expected_predictions,
    monkeypatch
):

    mock_model = Mock()

    mock_model.predict.return_value = np.asarray(
        [expected_predictions],
        dtype=np.float32
    )

    monkeypatch.setattr(
        rf,
        "load_model",
        lambda: mock_model
    )

    result = rf.predict_consumption(history)

    assert isinstance(result, list)

    assert len(result) == 48

    np.testing.assert_allclose(
        result,
        expected_predictions
    )

    mock_model.predict.assert_called_once()


def test_random_forest_input_shape(
    history,
    monkeypatch
):

    mock_model = Mock()

    mock_model.predict.return_value = np.full(
        (1, 48),
        0.20,
        dtype=np.float32
    )

    monkeypatch.setattr(
        rf,
        "load_model",
        lambda: mock_model
    )

    rf.predict_consumption(history)

    model_input = (
        mock_model.predict.call_args.args[0]
    )

    assert model_input.shape == (1, 48)

    np.testing.assert_allclose(
        model_input[0],
        history,
        atol=1e-7
    )


# ==================================================
# 5. SYNTHETIC CNN MODEL
# ==================================================

class MockCNN(torch.nn.Module):

    def __init__(self, output_value):

        super().__init__()

        self.output_value = output_value

        self.received_input = None

        self.gradient_enabled = None

    def forward(self, inputs):

        self.received_input = (
            inputs.detach().cpu().clone()
        )

        self.gradient_enabled = (
            torch.is_grad_enabled()
        )

        return torch.full(
            (inputs.shape[0], 48),
            self.output_value,
            dtype=inputs.dtype,
            device=inputs.device
        )


@pytest.fixture
def mock_cnn(monkeypatch):

    def create(
        output_value=0.0,
        mean=0.20,
        std=0.10
    ):

        model = MockCNN(output_value)

        model.eval()

        monkeypatch.setattr(
            cnn,
            "load_model",
            lambda: (model, mean, std)
        )

        return model

    return create


# ==================================================
# 6. CNN PREDICTION INTERFACE
# ==================================================

def test_cnn_prediction_shape(
    history,
    mock_cnn
):

    mock_cnn()

    result = cnn.predict_consumption(history)

    assert isinstance(result, list)

    assert len(result) == 48

    assert np.isfinite(result).all()


def test_cnn_input_tensor_shape(
    history,
    mock_cnn
):

    model = mock_cnn()

    cnn.predict_consumption(history)

    assert model.received_input.shape == (
        1, 1, 48
    )


def test_cnn_input_normalisation(
    history,
    mock_cnn
):

    mean = 0.20

    std = 0.10

    model = mock_cnn(
        mean=mean,
        std=std
    )

    cnn.predict_consumption(history)

    expected = (
        np.asarray(history, dtype=np.float32)
        - mean
    ) / std

    actual = (
        model.received_input
        .numpy()
        .reshape(-1)
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-6
    )


def test_cnn_inverse_normalisation(
    history,
    mock_cnn
):

    mock_cnn(
        output_value=2.0,
        mean=0.20,
        std=0.10
    )

    result = cnn.predict_consumption(history)

    # Expected: 2.0 * 0.10 + 0.20 = 0.40 kWh
    np.testing.assert_allclose(
        result,
        [0.40] * 48,
        atol=1e-6
    )


def test_cnn_negative_predictions_clipped(
    history,
    mock_cnn
):

    mock_cnn(
        output_value=-5.0,
        mean=0.20,
        std=0.10
    )

    result = cnn.predict_consumption(history)

    # Inverse transformation produces -0.30,
    # which must be clipped to zero.
    assert result == [0.0] * 48


def test_cnn_inference_disables_gradients(
    history,
    mock_cnn
):

    model = mock_cnn()

    cnn.predict_consumption(history)

    assert model.gradient_enabled is False


def test_cnn_prediction_deterministic(
    history,
    mock_cnn
):

    mock_cnn()

    first = cnn.predict_consumption(history)

    second = cnn.predict_consumption(history)

    assert first == second


# ==================================================
# 7. MOCK FORECASTING SERVICE EXECUTION
# ==================================================

@pytest.fixture
def mock_run_model(
    monkeypatch,
    expected_predictions
):

    # Match the NumPy array expected by the
    # actual forecasting service.
    mocked = Mock(
        return_value=np.asarray(
            expected_predictions,
            dtype=np.float32
        )
    )

    monkeypatch.setattr(
        service,
        "run_model",
        mocked
    )

    return mocked


# ==================================================
# 8. FORECASTING MODEL SELECTION
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["cnn", "random_forest", "baseline"]
)
def test_single_model_selection(
    history,
    model,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model=model
    )

    assert result["selected_model"] == model

    assert set(result["forecasts"]) == {model}

    mock_run_model.assert_called_once()


def test_both_models_selection(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="both"
    )

    assert result["selected_model"] == "both"

    assert set(result["forecasts"]) == {
        "cnn",
        "random_forest"
    }

    assert mock_run_model.call_count == 2


def test_default_forecasting_model(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history
    )

    assert result["selected_model"] == "cnn"

    assert "cnn" in result["forecasts"]


@pytest.mark.parametrize(
    "model",
    ["unknown", "gradient_boosting", ""]
)
def test_unsupported_forecasting_model(
    history,
    model
):

    with pytest.raises(ValueError):

        service.forecast_consumption(
            history,
            model=model
        )


# ==================================================
# 9. FORECASTING RESPONSE VALIDATION
# ==================================================

def test_forecasting_response_metadata(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="cnn"
    )

    assert result["status"] == "success"

    assert result["forecast_horizon_hours"] == 24

    assert result["interval_minutes"] == 30

    assert result[
        "number_of_predictions_per_model"
    ] == 48

    assert result["unit"] == "kWh"

    assert result["time_zone"] == "GMT"


def test_forecasting_prediction_count(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="cnn"
    )

    forecast = result["forecasts"]["cnn"]

    assert len(forecast["predictions"]) == 48

    assert len(forecast["intervals"]) == 48


def test_forecasting_interval_order(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="cnn"
    )

    intervals = result["forecasts"]["cnn"][
        "intervals"
    ]

    assert [
        item["interval"]
        for item in intervals
    ] == list(range(48))


def test_forecasting_interval_timestamps(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="cnn"
    )

    intervals = result["forecasts"]["cnn"][
        "intervals"
    ]

    expected = [
        f"{i // 2:02d}:{i % 2 * 30:02d}"
        for i in range(48)
    ]

    assert [
        item["time"]
        for item in intervals
    ] == expected


def test_forecasting_interval_consumption(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="cnn"
    )

    forecast = result["forecasts"]["cnn"]

    interval_consumption = [
        item["predicted_consumption_kwh"]
        for item in forecast["intervals"]
    ]

    np.testing.assert_allclose(
        interval_consumption,
        forecast["predictions"]
    )


def test_previous_day_consumption(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="cnn"
    )

    assert result[
        "previous_day_consumption_kwh"
    ] == pytest.approx(sum(history))


def test_forecasting_summary_available(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="cnn"
    )

    summary = result["forecasts"]["cnn"][
        "summary"
    ]

    assert isinstance(summary, dict)

    assert len(summary) > 0


def test_forecasting_json_compatibility(
    history,
    mock_run_model
):

    result = service.forecast_consumption(
        history,
        model="both"
    )

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result