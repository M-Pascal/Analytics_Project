"""Tests for SleepPredictor and PredictionService with the saved model."""
import json

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.models import SleepPredictor
from src.pipeline import PredictionService
from src.validator import FEATURE_ORDER, InputValidator
from tests.conftest import METADATA_PATH, MODEL_PATH, TEST_DATA_PATH


def test_model_loads_with_expected_classes(predictor):
    assert predictor.is_loaded
    assert predictor.load_error is None
    assert predictor.classes == ["Insomnia", "No Sleep Disorder",
                                 "Sleep Apnea"]


def test_predictions_match_direct_pipeline_and_metadata(predictor):
    test_data = pd.read_csv(TEST_DATA_PATH)
    pipeline = joblib.load(MODEL_PATH)
    direct = list(pipeline.predict(test_data[FEATURE_ORDER]))
    through_class = predictor.predict_many(test_data)
    assert through_class == direct

    # The saved test set reproduces the scores recorded in the metadata
    with open(METADATA_PATH) as file:
        metadata = json.load(file)
    actual = test_data["Sleep Disorder"]
    accuracy = round(accuracy_score(actual, direct), 4)
    assert accuracy == metadata["test_accuracy"]
    assert round(f1_score(actual, direct, average="macro"), 4) == \
        metadata["test_macro_f1"]


def test_single_prediction_returns_class_and_probabilities(predictor,
                                                           valid_answers):
    record, _, _ = InputValidator().validate(valid_answers)
    prediction, probabilities = predictor.predict(record)
    assert prediction in predictor.classes
    assert set(probabilities) == set(predictor.classes)
    assert abs(sum(probabilities.values()) - 1) < 0.001
    assert max(probabilities, key=probabilities.get) == prediction


def test_model_gives_same_output_after_saving_and_loading(tmp_path):
    original = joblib.load(MODEL_PATH)
    test_data = pd.read_csv(TEST_DATA_PATH)[FEATURE_ORDER]
    copy_path = tmp_path / "model_copy.joblib"
    joblib.dump(original, copy_path)
    reloaded = SleepPredictor(copy_path)
    expected = list(original.predict(test_data))
    assert reloaded.predict_many(test_data) == expected


def test_missing_model_file_is_reported(tmp_path):
    predictor = SleepPredictor(tmp_path / "missing.joblib")
    assert not predictor.is_loaded
    assert predictor.load_error == "The model file was not found."


def test_service_returns_400_for_invalid_answers(predictor):
    service = PredictionService(InputValidator(), predictor)
    response, status = service.predict({"age": 30})
    assert status == 400
    assert "fields" in response


def test_service_returns_prediction_for_valid_answers(predictor,
                                                      valid_answers):
    service = PredictionService(InputValidator(), predictor)
    response, status = service.predict(valid_answers)
    assert status == 200
    assert response["prediction"] in predictor.classes
    assert "does not diagnose" in response["disclaimer"]
