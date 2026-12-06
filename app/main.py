"""SleepWise Flask application: web pages and the prediction API.

Start it with:  python run.py   (or: flask --app app.main run)
"""
import json
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

from src.data_loader import DataLoader
from src.models import SleepPredictor
from src.pipeline import (DISCLAIMER, MAX_ROWS, BulkPredictionService,
                          PredictionService)
from src.validator import (CATEGORY_CHOICES, FEATURE_ORDER, FIELD_TO_COLUMN,
                           NUMERIC_LIMITS, InputValidator)

# This file is app/main.py, so the project folder is two levels up
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "final_model.pkl"
METADATA_PATH = PROJECT_DIR / "models" / "model_metadata.json"
DATA_PATH = (PROJECT_DIR / "data" / "raw"
             / "Sleep_health_and_lifestyle_dataset.csv")
TEST_DATA_PATH = PROJECT_DIR / "data" / "processed" / "test_preprocessed.csv"

# Uploaded files larger than 5 MB are rejected before they are read
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def load_metadata(path):
    """Read the model metadata JSON file, or return {} if it is unavailable."""
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}


def count_dataset_rows(path):
    """Count the dataset records for the homepage, or None on failure."""
    try:
        return DataLoader(path, ["Sleep Disorder"]).summary()["rows"]
    except (OSError, ValueError):
        return None


def load_examples(path, per_class=2):
    """Pick real people from the test set to show on the Examples page."""
    required = ["Person ID", "Sleep Disorder"] + FEATURE_ORDER
    try:
        test_data = DataLoader(path, required).load()
    except (OSError, ValueError):
        return []

    # The form only offers "Normal", so "Normal Weight" rows are left out
    test_data = test_data[test_data["BMI Category"] != "Normal Weight"]
    test_data = test_data.drop_duplicates(subset=FEATURE_ORDER)
    chosen = test_data.groupby("Sleep Disorder", sort=False).head(per_class)

    examples = []
    for row in chosen.to_dict("records"):
        answers = {field: row[column]
                   for field, column in FIELD_TO_COLUMN.items()}
        examples.append({"person_id": row["Person ID"],
                         "recorded": row["Sleep Disorder"],
                         "answers": answers})
    return examples


# Doctor videos on the homepage (checked to exist and allow embedding)
HOME_VIDEOS = [
    {"id": "fjVA_mmFmxU", "topic": "Healthy sleep",
     "title": "Tips for better sleep", "source": "Mayo Clinic"},
    {"id": "7zVCJhWuRPI", "topic": "Insomnia",
     "title": "Treatment options for insomnia", "source": "Cleveland Clinic"},
    {"id": "kkfYLUR6lKc", "topic": "Sleep apnea",
     "title": "What happens to your body with obstructive sleep apnea?",
     "source": "Mayo Clinic"},
]


def create_app(model_path=MODEL_PATH, metadata_path=METADATA_PATH,
               data_path=DATA_PATH, examples_path=TEST_DATA_PATH):
    """Build the Flask app and load the model once, at start-up."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    # These objects are created once and shared by every request
    predictor = SleepPredictor(model_path)
    validator = InputValidator()
    service = PredictionService(validator, predictor)
    bulk_service = BulkPredictionService(validator, predictor)
    metadata = load_metadata(metadata_path)
    dataset_rows = count_dataset_rows(data_path)
    examples = load_examples(examples_path)

    @app.route("/")
    def home():
        return render_template("index.html", active="home",
                               metadata=metadata, dataset_rows=dataset_rows,
                               videos=HOME_VIDEOS)

    @app.route("/self-check")
    def self_check():
        return render_template(
            "self_check.html", active="self-check",
            occupations=sorted(CATEGORY_CHOICES["occupation"]),
            limits=NUMERIC_LIMITS, disclaimer=DISCLAIMER)

    @app.route("/bulk-prediction")
    def bulk_prediction():
        return render_template(
            "bulk_prediction.html", active="bulk-prediction",
            columns=list(FIELD_TO_COLUMN.values()), max_rows=MAX_ROWS,
            occupations=sorted(CATEGORY_CHOICES["occupation"]),
            disclaimer=DISCLAIMER)

    @app.route("/examples")
    def examples_page():
        return render_template(
            "examples.html", active="examples", examples=examples,
            occupations=sorted(CATEGORY_CHOICES["occupation"]),
            limits=NUMERIC_LIMITS, disclaimer=DISCLAIMER,
            show_recorded=True, result_kicker="Example result",
            restart_text="Try Another Example")

    @app.route("/health")
    def health():
        body = {
            "status": "healthy" if predictor.is_loaded else "unhealthy",
            "model_loaded": predictor.is_loaded,
            "model": metadata.get("selected_model"),
            "classes": predictor.classes,
        }
        if not predictor.is_loaded:
            body["error"] = predictor.load_error
            return jsonify(body), 503
        return jsonify(body), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        if not request.is_json:
            return jsonify({"error": "The request body must be JSON."}), 400

        data = request.get_json(silent=True)
        if data is None:
            message = "The request body is not valid JSON."
            return jsonify({"error": message}), 400

        response, status_code = service.predict(data)
        return jsonify(response), status_code

    @app.route("/predict/bulk", methods=["POST"])
    def predict_bulk():
        upload = request.files.get("file")
        if upload is None or upload.filename == "":
            message = "Upload a .csv or .xlsx file in the 'file' field."
            return jsonify({"error": message}), 400

        output_format = request.args.get("format", "json").lower()
        if output_format not in {"json", "csv"}:
            return jsonify({"error": "format must be json or csv."}), 400

        response, status_code, csv_text = bulk_service.predict_file(
            upload.filename, upload.read())
        if status_code != 200 or output_format == "json":
            return jsonify(response), status_code

        # Send the uploaded table back with the prediction columns added
        headers = {"Content-Disposition":
                   "attachment; filename=sleepwise_predictions.csv"}
        return Response(csv_text, mimetype="text/csv", headers=headers)

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({"error": "Page or endpoint not found."}), 404

    @app.errorhandler(405)
    def method_not_allowed(error):
        return jsonify({"error": "This method is not allowed here."}), 405

    @app.errorhandler(413)
    def file_too_large(error):
        return jsonify({"error": "The file is larger than 5 MB."}), 413

    @app.errorhandler(500)
    def server_error(error):
        return jsonify({"error": "An unexpected server error occurred."}), 500

    return app


app = create_app()
