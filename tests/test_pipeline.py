"""Tests for the training code: preprocessing, models, evaluation, pipeline."""
import json

import pandas as pd
import pytest

from src.data_loader import DataLoader
from src.evaluation import evaluate_on_test
from src.models import build_model_pipeline, get_candidate_models
from src.pipeline import run_training_pipeline
from src.preprocessing import (build_preprocessor, clean_data,
                               grouped_train_test_split,
                               split_features_target)
from src.validator import FEATURE_ORDER
from tests.conftest import METADATA_PATH, PROJECT_DIR, RAW_DATA_PATH


@pytest.fixture(scope="module")
def clean():
    return clean_data(DataLoader(RAW_DATA_PATH).load())


@pytest.fixture(scope="module")
def split(clean):
    features, target, groups = split_features_target(clean)
    return grouped_train_test_split(features, target, groups)


def test_clean_data_fills_target_and_splits_blood_pressure(clean):
    assert len(clean) == 374
    assert "Blood Pressure" not in clean.columns
    assert clean["Sleep Disorder"].value_counts().to_dict() == {
        "No Sleep Disorder": 219, "Sleep Apnea": 78, "Insomnia": 77}
    assert clean.loc[0, "Systolic BP"] == 126
    assert clean.loc[0, "Diastolic BP"] == 83


def test_features_follow_the_model_column_order(clean):
    features, target, groups = split_features_target(clean)
    assert list(features.columns) == FEATURE_ORDER
    assert len(target) == len(groups) == 374


def test_split_keeps_identical_people_on_one_side(split):
    assert len(split["X_train"]) == 284
    assert len(split["X_test"]) == 90
    test_groups = pd.util.hash_pandas_object(split["X_test"], index=False)
    shared = set(split["train_groups"]) & set(test_groups)
    assert shared == set()


def test_split_matches_saved_processed_files(clean, split):
    saved_test = pd.read_csv(PROJECT_DIR / "data" / "processed"
                             / "test_preprocessed.csv")
    new_test = clean.loc[split["X_test"].index].reset_index(drop=True)
    assert list(new_test["Person ID"]) == list(saved_test["Person ID"])


def test_preprocessor_encodes_all_features(split):
    preprocessor = build_preprocessor(split["X_train"])
    matrix = preprocessor.fit_transform(split["X_train"])
    # 9 numeric columns + 2 genders + 11 occupations + 4 BMI categories
    assert matrix.shape == (284, 26)


def test_candidate_models_and_evaluation(split):
    models = get_candidate_models()
    assert len(models) == 7
    assert "Random Forest" in models

    model = build_model_pipeline(build_preprocessor(split["X_train"]),
                                 models["Random Forest"])
    model.fit(split["X_train"], split["y_train"])
    results = evaluate_on_test(model, split["X_test"], split["y_test"])
    assert round(results["accuracy"], 4) == 0.9333
    assert results["confusion_matrix"].sum() == 90


def test_training_pipeline_reproduces_saved_results(tmp_path):
    output = run_training_pipeline(processed_dir=tmp_path / "processed",
                                   model_dir=tmp_path / "models")
    assert output["model_path"].name == "final_model.pkl"
    assert output["model_path"].exists()
    assert output["comparison"].loc[0, "Model"] == "Random Forest"

    with open(METADATA_PATH) as file:
        saved_metadata = json.load(file)
    assert output["metadata"] == saved_metadata
