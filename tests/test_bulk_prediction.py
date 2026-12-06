"""Tests for BulkPredictionService and the /predict/bulk endpoint."""
import io

import joblib
import pandas as pd
import pytest

from src.pipeline import BulkPredictionService, to_field_name
from src.validator import InputValidator
from tests.conftest import MODEL_PATH, PROJECT_DIR, RAW_DATA_PATH

TEMPLATE_PATH = (PROJECT_DIR / "app" / "static" / "files"
                 / "sleepwise_bulk_template.csv")


@pytest.fixture
def bulk_service(predictor):
    return BulkPredictionService(InputValidator(), predictor)


def upload(client, file_bytes, filename, output_format="json"):
    """Send a file to /predict/bulk the same way the website does."""
    return client.post(f"/predict/bulk?format={output_format}",
                       data={"file": (io.BytesIO(file_bytes), filename)},
                       content_type="multipart/form-data")


def test_headers_are_converted_to_field_names():
    assert to_field_name("Sleep Duration") == "sleep_duration"
    assert to_field_name(" Physical Activity Level ") == \
        "physical_activity_level"
    assert to_field_name("systolic_bp") == "systolic_bp"


def test_template_file_is_predicted(bulk_service):
    response, status, csv_text = bulk_service.predict_file(
        "template.csv", TEMPLATE_PATH.read_bytes())
    assert status == 200
    assert response["summary"]["predicted"] == 3
    assert [result["row"] for result in response["results"]] == [2, 3, 4]
    assert "Predicted Sleep Disorder" in csv_text


def test_invalid_rows_are_reported_and_others_predicted(bulk_service):
    table = pd.read_csv(TEMPLATE_PATH, dtype=str)
    table.loc[1, "Age"] = "forty"
    table.loc[2, "Occupation"] = ""
    response, status, _ = bulk_service.predict_file(
        "people.csv", table.to_csv(index=False).encode())
    assert status == 200
    assert response["summary"] == {
        "total_rows": 3, "predicted": 1, "invalid": 2,
        "class_counts": {"Insomnia": 0, "No Sleep Disorder": 1,
                         "Sleep Apnea": 0}}
    assert response["results"][1]["errors"]["age"] == "Age must be a number."
    assert "occupation" in response["results"][2]["errors"]


def test_raw_dataset_matches_direct_model_predictions(bulk_service):
    response, status, _ = bulk_service.predict_file(
        "dataset.csv", RAW_DATA_PATH.read_bytes())
    assert status == 200
    assert response["summary"]["predicted"] == 374

    # The Blood Pressure column ('126/83') is split like in the notebook
    data = pd.read_csv(RAW_DATA_PATH)
    pressure = data["Blood Pressure"].str.split("/", expand=True).astype(int)
    data["Systolic BP"] = pressure[0]
    data["Diastolic BP"] = pressure[1]
    model = joblib.load(MODEL_PATH)
    direct = list(model.predict(data[list(model.feature_names_in_)]))
    from_file = [result["prediction"] for result in response["results"]]
    assert from_file == direct


def test_file_problems_return_400(bulk_service):
    _, status, _ = bulk_service.predict_file("notes.txt", b"hello")
    assert status == 400

    response, status, _ = bulk_service.predict_file(
        "short.csv", b"Gender,Age\nMale,30\n")
    assert status == 400
    assert response["error"].startswith("Missing required columns")

    _, status, _ = bulk_service.predict_file("broken.xlsx", b"not excel")
    assert status == 400


def test_too_many_rows_returns_400(predictor):
    small_service = BulkPredictionService(InputValidator(), predictor,
                                          max_rows=2)
    response, status, _ = small_service.predict_file(
        "template.csv", TEMPLATE_PATH.read_bytes())
    assert status == 400
    assert "limit is 2 rows" in response["error"]


def test_bulk_endpoint_accepts_csv_and_excel(client):
    csv_response = upload(client, TEMPLATE_PATH.read_bytes(), "people.csv")
    assert csv_response.status_code == 200

    excel_file = io.BytesIO()
    pd.read_csv(TEMPLATE_PATH).to_excel(excel_file, index=False)
    excel_response = upload(client, excel_file.getvalue(), "people.xlsx")
    assert excel_response.status_code == 200
    assert excel_response.get_json()["results"] == \
        csv_response.get_json()["results"]


def test_bulk_endpoint_returns_csv_download(client):
    response = upload(client, RAW_DATA_PATH.read_bytes(), "dataset.csv",
                      output_format="csv")
    assert response.status_code == 200
    assert response.mimetype == "text/csv"
    assert "attachment" in response.headers["Content-Disposition"]
    result = pd.read_csv(io.BytesIO(response.data), keep_default_na=False)
    assert len(result) == 374
    assert "Probability Sleep Apnea" in result.columns
    # The original values, including the text "None", are unchanged
    assert result["Sleep Disorder"].iloc[0] == "None"


def test_bulk_endpoint_requires_a_file(client):
    response = client.post("/predict/bulk")
    assert response.status_code == 400
    assert "file" in response.get_json()["error"]


def test_bulk_page_loads(client):
    response = client.get("/bulk-prediction")
    assert response.status_code == 200
    assert b'id="bulkForm"' in response.data
