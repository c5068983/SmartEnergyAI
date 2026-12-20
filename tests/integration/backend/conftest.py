import numpy as np
import pandas as pd
import pytest

from django.contrib.auth import get_user_model
from rest_framework.test import APIClient

from services import household_service
from services import tariff_service


# ==================================================
# 1. AUTHENTICATED API CLIENT
# ==================================================

@pytest.fixture
def energy_client(db):

    user = get_user_model().objects.create_user(
        username="energy_api_user",
        password="TestPassword123!"
    )

    client = APIClient()

    client.force_login(user)

    return client


# ==================================================
# 2. SYNTHETIC TARIFF DATASET
# ==================================================

@pytest.fixture
def energy_mock_tariffs(monkeypatch):

    timestamps = pd.date_range(
        start="2013-11-14",
        periods=48,
        freq="30min"
    )

    standard = pd.DataFrame({

        "household_id": ["TEST001"] * 48,

        "timestamp": timestamps,

        "tariff_type": ["Std"] * 48,

        "tariff_level": ["flat"] * 48,

        "price_gbp_per_kwh": [0.2] * 48
    })

    variable = pd.DataFrame({

        "household_id": ["TEST002"] * 48,

        "timestamp": timestamps,

        "tariff_type": ["ToU"] * 48,

        "tariff_level": (
            ["low"] * 24 + ["high"] * 24
        ),

        "price_gbp_per_kwh": (
            [0.1] * 24 + [0.4] * 24
        )
    })

    dataset = pd.concat(
        [standard, variable],
        ignore_index=True
    )

    monkeypatch.setattr(
        tariff_service,
        "load_tariff_data",
        lambda split="test": dataset
    )

    return dataset


# ==================================================
# 3. SYNTHETIC FORECASTING DATASET
# ==================================================

@pytest.fixture
def energy_mock_history(monkeypatch):

    dataset = {

        "X": np.array([
            [0.2] * 48,
            [0.2] * 48
        ], dtype=np.float32),

        "y": np.array([
            [0.8] * 48,
            [0.8] * 48
        ], dtype=np.float32),

        "household_ids": np.array([
            "TEST001",
            "TEST002"
        ]),

        "forecast_starts": np.array([
            "2013-11-14",
            "2013-11-14"
        ], dtype="datetime64[us]")
    }

    monkeypatch.setattr(
        household_service,
        "load_dataset",
        lambda split="test": dataset
    )

    return dataset