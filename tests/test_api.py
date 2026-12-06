"""Tests for the Flask routes, using Flask's test client."""
from app.main import TEST_DATA_PATH, create_app, load_examples
from src.validator import InputValidator


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"SleepWise" in response.data
    assert b"Start Your Self-Check" in response.data
    assert response.data.count(b"youtube-nocookie.com/embed/") == 3
    assert b"API documentation" not in response.data


def test_self_check_page_loads(client):
    response = client.get("/self-check")
    assert response.status_code == 200
    assert b'id="selfCheckForm"' in response.data
    assert b"images/doctor_blood_pressure.jpg" in response.data


def test_images_are_served(client):
    for name in ["doctor_blood_pressure.jpg", "smartwatch_heart_rate.jpg"]:
        response = client.get(f"/static/images/{name}")
        assert response.status_code == 200
        assert response.mimetype == "image/jpeg"
        response.close()


def test_examples_page_shows_example_cards(client):
    response = client.get("/examples")
    assert response.status_code == 200
    assert response.data.count(b"Use This Example") == 6
    assert b'id="selfCheckForm"' in response.data


def test_examples_are_valid_test_set_people():
    examples = load_examples(TEST_DATA_PATH)
    recorded = [example["recorded"] for example in examples]
    assert sorted(set(recorded)) == ["Insomnia", "No Sleep Disorder",
                                     "Sleep Apnea"]
    assert all(recorded.count(label) == 2 for label in recorded)
    for example in examples:
        record, errors, warnings = InputValidator().validate(
            example["answers"])
        assert errors == {}
    assert load_examples(TEST_DATA_PATH.parent / "missing.csv") == []


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "healthy"
    assert response.get_json()["model_loaded"] is True


def test_health_reports_missing_model(tmp_path):
    app = create_app(model_path=tmp_path / "missing.joblib")
    response = app.test_client().get("/health")
    body = response.get_json()
    assert response.status_code == 503
    assert body["status"] == "unhealthy"
    assert body["model_loaded"] is False


def test_predict_with_valid_request(client, valid_answers):
    response = client.post("/predict", json=valid_answers)
    body = response.get_json()
    assert response.status_code == 200
    assert body["prediction"] in {"No Sleep Disorder", "Insomnia",
                                  "Sleep Apnea"}
    assert set(body["probabilities"]) == {"No Sleep Disorder", "Insomnia",
                                          "Sleep Apnea"}
    assert body["message"]


def test_predict_with_invalid_request(client, valid_answers):
    valid_answers["daily_steps"] = -5
    del valid_answers["gender"]
    response = client.post("/predict", json=valid_answers)
    body = response.get_json()
    assert response.status_code == 400
    assert set(body["fields"]) == {"daily_steps", "gender"}


def test_predict_rejects_non_json(client):
    response = client.post("/predict", data="age=30",
                           content_type="text/plain")
    assert response.status_code == 400


def test_predict_rejects_broken_json(client):
    response = client.post("/predict", data="{bad json",
                           content_type="application/json")
    assert response.status_code == 400


def test_predict_only_accepts_post(client):
    response = client.get("/predict")
    assert response.status_code == 405
