"""SleepWise: Flask web application for the sleep disorder prediction model."""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_sleep_disorder_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

# Allowed range for each numeric question
NUMERIC_RANGES = {
    "age": (18, 85),
    "sleep_hours": (1, 12),
}

# Allowed answers for each category question
CATEGORY_OPTIONS = {
    "sex": ["Male", "Female"],
    "smoked_100_cigarettes": ["Yes", "No"],
    "alcohol_12_drinks": ["Yes", "No"],
    "vigorous_work": ["Yes", "No"],
    "vigorous_recreation": ["Yes", "No"],
    "moderate_recreation": ["Yes", "No"],
}

# Lifestyle questions that may be skipped, as in the survey data
OPTIONAL_QUESTIONS = [
    "smoked_100_cigarettes",
    "alcohol_12_drinks",
    "vigorous_work",
    "vigorous_recreation",
    "moderate_recreation",
]

# Training capped age at 80 because NHANES top-codes older ages
AGE_CAP = 80

app = Flask(__name__)

# Load the trained model and its verified metadata once at startup
model = joblib.load(MODEL_PATH)
with open(METADATA_PATH) as metadata_file:
    metadata = json.load(metadata_file)

FEATURES = metadata["numerical_features"] + metadata["categorical_features"]
THRESHOLD = float(model.threshold)


def validate_answers(data):
    """Check the submitted answers and return (clean_answers, errors)."""
    errors = {}
    answers = {}

    if not isinstance(data, dict):
        return None, {"request": "Send the answers as a JSON object."}

    for feature, (low, high) in NUMERIC_RANGES.items():
        value = data.get(feature)
        if value is None or value == "":
            errors[feature] = "This question is required."
            continue
        if isinstance(value, bool):
            errors[feature] = "Please enter a number."
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors[feature] = "Please enter a number."
            continue
        if not math.isfinite(number) or not low <= number <= high:
            errors[feature] = f"Please enter a value between {low} and {high}."
            continue
        answers[feature] = number

    for feature, options in CATEGORY_OPTIONS.items():
        value = data.get(feature)
        if value is None and feature in OPTIONAL_QUESTIONS:
            answers[feature] = None
        elif value in options:
            answers[feature] = value
        elif value is None or value == "":
            errors[feature] = "This question is required."
        else:
            errors[feature] = "Please choose one of the listed options."

    return answers, errors


@app.route("/")
def home():
    return render_template("index.html", metadata=metadata, active="home")


@app.route("/self-check")
def self_check():
    return render_template("self_check.html", active="self-check")


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    answers, errors = validate_answers(data)
    if errors:
        return jsonify({"error": "Some answers are invalid.",
                        "fields": errors}), 400

    answers["age"] = min(answers["age"], AGE_CAP)

    # Build a one-row table with the columns in the order used in training
    input_data = pd.DataFrame([answers], columns=FEATURES)

    probability = float(model.predict_proba(input_data)[0, 1])
    prediction = int(model.predict(input_data)[0])

    if prediction == 1:
        label = "Higher Estimated Likelihood"
        message = ("Your responses are more similar to survey participants "
                   "who reported having previously received a sleep "
                   "disorder diagnosis.")
    else:
        label = "Lower Estimated Likelihood"
        message = ("Your responses are more similar to survey participants "
                   "who did not report a previous sleep disorder diagnosis.")

    return jsonify({
        "prediction": prediction,
        "label": label,
        "probability": round(probability, 4),
        "threshold": THRESHOLD,
        "message": message,
        "model_name": metadata["model_name"],
    })


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Endpoint not found."}), 404
    return render_template("index.html", metadata=metadata,
                           active="home"), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"error": "Method not allowed."}), 405


@app.errorhandler(500)
def server_error(error):
    return jsonify({"error": "The prediction could not be completed. "
                             "Please try again later."}), 500


if __name__ == "__main__":
    app.run(debug=False)
