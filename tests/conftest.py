"""Shared test data and objects."""
from pathlib import Path

import pytest

from app.main import create_app
from src.models import SleepPredictor

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "final_model.pkl"
METADATA_PATH = PROJECT_DIR / "models" / "model_metadata.json"
RAW_DATA_PATH = (PROJECT_DIR / "data" / "raw"
                 / "Sleep_health_and_lifestyle_dataset.csv")
TEST_DATA_PATH = PROJECT_DIR / "data" / "processed" / "test_preprocessed.csv"


@pytest.fixture
def valid_answers():
    """A complete and valid set of Self-Check answers."""
    return {
        "gender": "Male",
        "age": 44,
        "occupation": "Salesperson",
        "sleep_duration": 6.4,
        "quality_of_sleep": 6,
        "physical_activity_level": 45,
        "stress_level": 7,
        "bmi_category": "Overweight",
        "heart_rate": 72,
        "daily_steps": 6000,
        "systolic_bp": 135,
        "diastolic_bp": 90,
    }


@pytest.fixture(scope="session")
def predictor():
    """The real saved model, loaded once for all tests."""
    return SleepPredictor(MODEL_PATH)


@pytest.fixture(scope="session")
def client():
    """Flask test client for the real application."""
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()
