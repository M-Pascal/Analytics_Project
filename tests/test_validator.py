"""Tests for the InputValidator class."""
import pandas as pd

from src.validator import (CATEGORY_CHOICES, FEATURE_ORDER, TRAINING_RANGES,
                           InputValidator)
from tests.conftest import RAW_DATA_PATH

validator = InputValidator()


def test_valid_answers_are_converted_to_model_columns(valid_answers):
    record, errors, warnings = validator.validate(valid_answers)
    assert errors == {}
    assert warnings == []
    assert set(record) == set(FEATURE_ORDER)
    assert record["Sleep Duration"] == 6.4
    assert record["Age"] == 44 and isinstance(record["Age"], int)


def test_choices_ignore_letter_case(valid_answers):
    valid_answers["gender"] = "female"
    valid_answers["occupation"] = " software engineer "
    record, errors, _ = validator.validate(valid_answers)
    assert errors == {}
    assert record["Gender"] == "Female"
    assert record["Occupation"] == "Software Engineer"


def test_missing_answers_are_reported(valid_answers):
    del valid_answers["age"]
    valid_answers["occupation"] = ""
    record, errors, _ = validator.validate(valid_answers)
    assert record == {}
    assert errors["age"] == "Age is required."
    assert errors["occupation"] == "Occupation is required."


def test_invalid_values_are_rejected(valid_answers):
    valid_answers["age"] = "forty"
    valid_answers["heart_rate"] = 500
    valid_answers["stress_level"] = 5.5
    valid_answers["quality_of_sleep"] = True
    valid_answers["occupation"] = "Pilot"
    _, errors, _ = validator.validate(valid_answers)
    assert set(errors) == {"age", "heart_rate", "stress_level",
                           "quality_of_sleep", "occupation"}
    assert "between 40 and 200" in errors["heart_rate"]
    assert "whole number" in errors["stress_level"]


def test_systolic_must_be_higher_than_diastolic(valid_answers):
    valid_answers["systolic_bp"] = 80
    valid_answers["diastolic_bp"] = 90
    _, errors, _ = validator.validate(valid_answers)
    assert "systolic_bp" in errors


def test_request_must_be_a_dictionary():
    record, errors, _ = validator.validate(["not", "a", "dict"])
    assert record == {}
    assert "request" in errors


def test_values_outside_training_data_give_a_warning(valid_answers):
    valid_answers["age"] = 22
    _, errors, warnings = validator.validate(valid_answers)
    assert errors == {}
    assert len(warnings) == 1
    assert "Age (22)" in warnings[0]


def test_rules_match_the_training_dataset():
    data = pd.read_csv(RAW_DATA_PATH)
    pressure = data["Blood Pressure"].str.split("/", expand=True).astype(int)
    assert TRAINING_RANGES["age"] == (data["Age"].min(), data["Age"].max())
    assert TRAINING_RANGES["systolic_bp"] == (pressure[0].min(),
                                              pressure[0].max())
    assert CATEGORY_CHOICES["occupation"] == set(data["Occupation"])
    assert CATEGORY_CHOICES["bmi_category"] == set(data["BMI Category"])
