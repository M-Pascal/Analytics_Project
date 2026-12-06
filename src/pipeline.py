"""End-to-end pipelines: model training and predictions for the web app.

Training:     python -m src.pipeline
Prediction:   PredictionService (one person) and BulkPredictionService
              (a CSV or Excel file), both used by app/main.py.
"""
import argparse
import io
import json
from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import DataLoader
from src.evaluation import compare_models, evaluate_on_test
from src.models import build_model_pipeline, get_candidate_models
from src.preprocessing import (TARGET, build_preprocessor, clean_data,
                               grouped_train_test_split, save_split,
                               split_features_target)
from src.validator import FIELD_TO_COLUMN

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = (PROJECT_DIR / "data" / "raw"
                 / "Sleep_health_and_lifestyle_dataset.csv")
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_FILE = "final_model.pkl"
METADATA_FILE = "model_metadata.json"


def run_training_pipeline(data_path=RAW_DATA_PATH,
                          processed_dir=PROCESSED_DIR, model_dir=MODEL_DIR):
    """Clean, split, compare models, evaluate and save the best model.

    Returns a dictionary with the comparison table, the test metrics and the
    paths of the saved files.
    """
    raw_data = DataLoader(data_path, [TARGET, "Blood Pressure"]).load()
    clean = clean_data(raw_data)
    features, target, groups = split_features_target(clean)
    split = grouped_train_test_split(features, target, groups)
    save_split(clean, split, processed_dir)

    # Compare every candidate on the training data only
    preprocessor = build_preprocessor(split["X_train"])
    models = get_candidate_models()
    comparison = compare_models(models, preprocessor, split["X_train"],
                                split["y_train"], split["train_groups"])

    # Refit the best model on all training data and test it once
    best_name = comparison.loc[0, "Model"]
    best_model = build_model_pipeline(preprocessor, models[best_name])
    best_model.fit(split["X_train"], split["y_train"])
    test_results = evaluate_on_test(best_model, split["X_test"],
                                    split["y_test"])

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / MODEL_FILE
    joblib.dump(best_model, model_path)

    metadata = {
        "dataset": Path(data_path).name,
        "selected_model": best_name,
        "target": TARGET,
        "classes": sorted(target.unique().tolist()),
        "feature_columns": split["X_train"].columns.tolist(),
        "grouped_holdout": True,
        "test_accuracy": round(float(test_results["accuracy"]), 4),
        "test_macro_f1": round(float(test_results["macro_f1"]), 4),
        "test_weighted_f1": round(float(test_results["weighted_f1"]), 4),
        "test_balanced_accuracy": round(
            float(test_results["balanced_accuracy"]), 4),
    }
    metadata_path = model_dir / METADATA_FILE
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return {
        "comparison": comparison,
        "test_results": test_results,
        "metadata": metadata,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }


def main():
    """Command line entry point: python -m src.pipeline"""
    parser = argparse.ArgumentParser(description="Train the SleepWise model.")
    parser.add_argument("--processed-dir", default=PROCESSED_DIR,
                        help="where to save the train/test CSV files")
    parser.add_argument("--model-dir", default=MODEL_DIR,
                        help="where to save the model and its metadata")
    arguments = parser.parse_args()

    output = run_training_pipeline(processed_dir=arguments.processed_dir,
                                   model_dir=arguments.model_dir)
    print("Model comparison (grouped cross-validation):")
    print(output["comparison"].round(3).to_string(index=False))
    print("\nSelected model:", output["metadata"]["selected_model"])
    print("Test accuracy:", output["metadata"]["test_accuracy"])
    print("Test macro F1:", output["metadata"]["test_macro_f1"])
    print("\nClassification report:")
    print(output["test_results"]["report"])
    print("Saved model:", output["model_path"])
    print("Saved metadata:", output["metadata_path"])


# ===== Prediction pipeline for one person (POST /predict) =====

DISCLAIMER = ("This self-check is an educational machine learning tool. It "
              "does not diagnose sleep disorders or replace professional "
              "medical evaluation.")

# Short explanation shown for each predicted class
CLASS_MESSAGES = {
    "No Sleep Disorder": ("Based on your answers, the model predicts no "
                          "sleep disorder."),
    "Insomnia": ("Based on your answers, the model predicts insomnia. "
                 "Consider talking to a health professional about your "
                 "sleep."),
    "Sleep Apnea": ("Based on your answers, the model predicts sleep apnea. "
                    "Consider talking to a health professional about your "
                    "sleep."),
}


def build_recommendations(record):
    """Return simple lifestyle tips for values that look low or high.

    The limits follow common adult health guidance (for example at least
    7 hours of sleep, 30 active minutes a day and blood pressure below
    120/80), not the ranges of the training data.
    """
    tips = []
    sleep = record["Sleep Duration"]
    if sleep < 7:
        tips.append(f"You sleep about {sleep:g} hours. Adults need at least "
                    "7 hours, so try a regular bedtime and a little more "
                    "sleep each night.")
    elif sleep > 9:
        tips.append(f"You sleep about {sleep:g} hours, which is more than "
                    "most adults need (7 to 9). If you still feel tired, "
                    "mention it to a doctor.")

    if record["Quality of Sleep"] <= 5:
        tips.append("Your sleep quality is low. A dark, quiet bedroom, a "
                    "fixed wake-up time and less screen time before bed can "
                    "help.")
    if record["Stress Level"] >= 7:
        tips.append("Your stress level is high. Regular exercise, "
                    "relaxation or breathing exercises and talking to "
                    "someone you trust can help lower it.")
    if record["Physical Activity Level"] < 30:
        tips.append(f"You are active for about "
                    f"{record['Physical Activity Level']} minutes a day. Try "
                    "to reach at least 30 minutes of activity most days.")
    if record["Daily Steps"] < 5000:
        tips.append(f"You walk about {record['Daily Steps']} steps a day. "
                    "Try to increase this step by step, for example with "
                    "short walks during the day.")

    heart_rate = record["Heart Rate"]
    if heart_rate > 100:
        tips.append(f"Your resting heart rate ({heart_rate} bpm) is high. "
                    "A normal resting rate is 60 to 100 bpm, so consider "
                    "checking it with a doctor.")

    systolic = record["Systolic BP"]
    diastolic = record["Diastolic BP"]
    if systolic >= 120 or diastolic >= 80:
        tips.append(f"Your blood pressure ({systolic}/{diastolic}) is higher "
                    "than the normal level (below 120/80). Less salt, "
                    "regular activity and a check-up with a doctor can "
                    "help.")
    elif systolic < 90 or diastolic < 60:
        tips.append(f"Your blood pressure ({systolic}/{diastolic}) is low. "
                    "If you often feel dizzy or tired, talk to a doctor.")

    if record["BMI Category"] in {"Overweight", "Obese"}:
        tips.append("Your BMI category is above the normal range. Balanced "
                    "meals and regular activity can help you reach a "
                    "healthier weight.")
    return tips


class PredictionService:
    """Validate answers, run the model and build a consistent response."""

    def __init__(self, validator, predictor):
        """Composition: the service uses a validator and a predictor."""
        self.validator = validator
        self.predictor = predictor

    def predict(self, data):
        """Return (response dictionary, HTTP status code) for one request."""
        if not self.predictor.is_loaded:
            return {"error": "The prediction model is not available."}, 503

        record, errors, warnings = self.validator.validate(data)
        if errors:
            return {"error": "Some answers are missing or invalid.",
                    "fields": errors}, 400

        try:
            prediction, probabilities = self.predictor.predict(record)
        except Exception:
            # Internal details stay on the server, never in the response
            return {"error": "The prediction could not be completed."}, 500

        response = {
            "prediction": prediction,
            "probabilities": probabilities,
            "message": CLASS_MESSAGES.get(
                prediction,
                "The model identified patterns associated with this class."),
            "recommendations": build_recommendations(record),
            "warnings": warnings,
            "disclaimer": DISCLAIMER,
        }
        return response, 200


# ===== Bulk prediction pipeline from a file (POST /predict/bulk) =====

# File types that can be uploaded (.xlsx needs the openpyxl package)
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}

# Largest number of people in one file
MAX_ROWS = 1000

# Row 1 of a spreadsheet holds the headers, so the first person is on row 2
FIRST_DATA_ROW = 2


def to_field_name(header):
    """Turn a column header such as 'Sleep Duration' into 'sleep_duration'."""
    text = str(header).strip().lower()
    for character in [" ", "-", "."]:
        text = text.replace(character, "_")
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_")


def clean_cell(value):
    """Return None for an empty cell and a plain Python value otherwise."""
    if value is None:
        return None
    if not isinstance(value, str) and pd.isna(value):
        return None
    # numpy numbers (for example numpy.int64) become normal Python numbers
    if hasattr(value, "item"):
        return value.item()
    return value


class BulkPredictionService:
    """Read an uploaded table, check every row and predict the valid ones."""

    def __init__(self, validator, predictor, max_rows=MAX_ROWS):
        """Composition: reuse the same validator and predictor as /predict."""
        self.validator = validator
        self.predictor = predictor
        self.max_rows = max_rows

    def read_file(self, filename, file_bytes):
        """Return the uploaded CSV or Excel file as a DataFrame."""
        extension = Path(filename).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise ValueError("Please upload a .csv or .xlsx file.")

        # Only empty cells count as missing, so text like "None" is kept
        options = {"keep_default_na": False, "na_values": [""]}
        try:
            if extension == ".csv":
                table = pd.read_csv(io.BytesIO(file_bytes), **options)
            else:
                table = pd.read_excel(io.BytesIO(file_bytes),
                                      engine="openpyxl", **options)
        except Exception as error:
            # Damaged or wrongly named files raise many different errors
            raise ValueError(f"The {extension} file could not be read. Check "
                             "that it is a valid file.") from error

        if table.empty:
            raise ValueError("The file has no data rows.")
        if len(table) > self.max_rows:
            raise ValueError(f"The file has {len(table)} rows. The limit is "
                             f"{self.max_rows} rows per file.")
        return table

    def prepare_columns(self, table):
        """Return a copy of the table with the model's field names as headers.

        Headers may use the dataset names ('Sleep Duration') or the API names
        ('sleep_duration'). A 'Blood Pressure' column such as '126/83' is
        split into systolic and diastolic values.
        """
        prepared = table.copy()
        prepared.columns = [to_field_name(column) for column in table.columns]

        has_split_pressure = {"systolic_bp", "diastolic_bp"} <= set(prepared)
        if "blood_pressure" in prepared and not has_split_pressure:
            systolic_values = []
            diastolic_values = []
            for value in prepared["blood_pressure"]:
                parts = str(value).split("/")
                if len(parts) == 2:
                    systolic_values.append(parts[0].strip())
                    diastolic_values.append(parts[1].strip())
                else:
                    systolic_values.append(clean_cell(value))
                    diastolic_values.append(None)
            prepared["systolic_bp"] = systolic_values
            prepared["diastolic_bp"] = diastolic_values

        # A set difference lists every required column the file does not have
        missing = set(FIELD_TO_COLUMN) - set(prepared.columns)
        if missing:
            names = [FIELD_TO_COLUMN[field] for field in sorted(missing)]
            raise ValueError("Missing required columns: " + ", ".join(names))
        return prepared

    def predict_file(self, filename, file_bytes):
        """Return (response, HTTP status, results CSV text or None)."""
        if not self.predictor.is_loaded:
            message = "The prediction model is not available."
            return {"error": message}, 503, None

        try:
            table = self.read_file(filename, file_bytes)
            prepared = self.prepare_columns(table)
        except ValueError as error:
            return {"error": str(error)}, 400, None

        results, valid_records, valid_positions = self._check_rows(prepared)

        try:
            predictions = self.predictor.predict_records(valid_records)
        except Exception:
            # Internal details stay on the server, never in the response
            message = "The predictions could not be completed."
            return {"error": message}, 500, None

        for position, (label, probabilities) in zip(valid_positions,
                                                    predictions):
            results[position]["prediction"] = label
            results[position]["probabilities"] = probabilities

        response = {
            "summary": self._summarise(results),
            "results": results,
            "disclaimer": DISCLAIMER,
        }
        return response, 200, self.results_to_csv(table, results)

    def _check_rows(self, prepared):
        """Validate each row and collect the records that can be predicted."""
        results = []
        valid_records = []
        valid_positions = []

        for position, (_, row) in enumerate(prepared.iterrows()):
            answers = {}
            for field in FIELD_TO_COLUMN:
                answers[field] = clean_cell(row[field])

            record, errors, warnings = self.validator.validate(answers)
            result = {"row": position + FIRST_DATA_ROW}
            if errors:
                result["status"] = "invalid"
                result["errors"] = errors
            else:
                result["status"] = "predicted"
                result["warnings"] = warnings
                valid_records.append(record)
                valid_positions.append(position)
            results.append(result)

        return results, valid_records, valid_positions

    def _summarise(self, results):
        """Count rows by status and by predicted class."""
        class_counts = {}
        for label in self.predictor.classes:
            class_counts[label] = 0

        predicted = 0
        for result in results:
            if result["status"] == "predicted":
                predicted += 1
                class_counts[result["prediction"]] += 1

        return {
            "total_rows": len(results),
            "predicted": predicted,
            "invalid": len(results) - predicted,
            "class_counts": class_counts,
        }

    def results_to_csv(self, table, results):
        """Return the uploaded table with the prediction columns added."""
        output = table.copy()
        predictions = []
        notes = []
        probability_columns = {}
        for label in self.predictor.classes:
            probability_columns[label] = []

        for result in results:
            if result["status"] == "predicted":
                predictions.append(result["prediction"])
                notes.append(" ".join(result["warnings"]))
                for label in self.predictor.classes:
                    probability_columns[label].append(
                        result["probabilities"].get(label))
            else:
                predictions.append("")
                notes.append(" ".join(result["errors"].values()))
                for label in self.predictor.classes:
                    probability_columns[label].append(None)

        output["Predicted Sleep Disorder"] = predictions
        for label, values in probability_columns.items():
            output[f"Probability {label}"] = values
        output["Notes"] = notes
        return output.to_csv(index=False)


if __name__ == "__main__":
    main()
