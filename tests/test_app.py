"""Unit tests for the SleepWise Flask application and the saved model."""
import pandas as pd
import pytest

from app import app, metadata, model

VALID_ANSWERS = {
    "age": 45,
    "sex": "Female",
    "sleep_hours": 5,
    "smoked_100_cigarettes": "Yes",
    "alcohol_12_drinks": "No",
    "vigorous_work": "No",
    "vigorous_recreation": "No",
    "moderate_recreation": "Yes",
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def post_answers(client, answers):
    return client.post("/api/predict", json=answers)


def test_pages_load(client):
    assert client.get("/").status_code == 200
    assert client.get("/self-check").status_code == 200


@pytest.mark.parametrize("path", [
    "/static/css/style.css",
    "/static/js/self_check.js",
    "/static/vendor/bootstrap/bootstrap.min.css",
    "/static/vendor/bootstrap/bootstrap.bundle.min.js",
    "/static/vendor/bootstrap-icons/bootstrap-icons.min.css",
    "/static/vendor/bootstrap-icons/fonts/bootstrap-icons.woff2",
])
def test_static_files_are_served(client, path):
    assert client.get(path).status_code == 200


def test_pages_link_the_stylesheets(client):
    page = client.get("/").get_data(as_text=True)
    assert "/static/css/style.css" in page
    assert "/static/vendor/bootstrap/bootstrap.min.css" in page
    assert "{%" not in page


def test_home_page_shows_metadata_values(client):
    page = client.get("/").get_data(as_text=True)
    assert f"{metadata['positive_rate_percent']}%" in page
    assert f"{metadata['test_metrics']['pr_auc']:.3f}" in page


def test_model_expects_questionnaire_features():
    expected = (metadata["numerical_features"]
                + metadata["categorical_features"])
    assert list(model.estimator_.feature_names_in_) == expected
    assert model.threshold == metadata["threshold"]


def test_valid_request_returns_prediction(client):
    response = post_answers(client, VALID_ANSWERS)
    result = response.get_json()
    assert response.status_code == 200
    assert 0 <= result["probability"] <= 1
    assert result["prediction"] in (0, 1)
    assert result["threshold"] == metadata["threshold"]


def test_label_follows_threshold(client):
    result = post_answers(client, VALID_ANSWERS).get_json()
    expected = int(result["probability"] >= result["threshold"])
    assert result["prediction"] == expected
    if expected == 1:
        assert result["label"] == "Higher Estimated Likelihood"
    else:
        assert result["label"] == "Lower Estimated Likelihood"


def test_api_matches_model_directly(client):
    result = post_answers(client, VALID_ANSWERS).get_json()
    input_data = pd.DataFrame([VALID_ANSWERS])
    direct_probability = model.predict_proba(input_data)[0, 1]
    assert result["probability"] == pytest.approx(direct_probability,
                                                  abs=1e-4)


def test_skipped_lifestyle_answer_is_accepted(client):
    answers = dict(VALID_ANSWERS, vigorous_work=None)
    assert post_answers(client, answers).status_code == 200


def test_age_above_80_is_capped_like_training(client):
    result_80 = post_answers(client, dict(VALID_ANSWERS, age=80))
    result_85 = post_answers(client, dict(VALID_ANSWERS, age=85))
    assert (result_80.get_json()["probability"]
            == result_85.get_json()["probability"])


@pytest.mark.parametrize("field, value", [
    ("age", 15),
    ("age", 120),
    ("age", "twenty"),
    ("age", True),
    ("sleep_hours", 0),
    ("sleep_hours", 30),
    ("sex", "Other"),
    ("smoked_100_cigarettes", "Maybe"),
])
def test_invalid_values_return_400(client, field, value):
    response = post_answers(client, dict(VALID_ANSWERS, **{field: value}))
    assert response.status_code == 400
    assert field in response.get_json()["fields"]


@pytest.mark.parametrize("field", ["age", "sleep_hours", "sex"])
def test_missing_required_field_returns_400(client, field):
    answers = dict(VALID_ANSWERS)
    del answers[field]
    assert post_answers(client, answers).status_code == 400


def test_non_json_body_returns_400(client):
    response = client.post("/api/predict", data="not json")
    assert response.status_code == 400


def test_get_on_predict_is_not_allowed(client):
    assert client.get("/api/predict").status_code == 405


def test_training_data_is_not_public(client):
    assert client.get("/data/raw/NHANES_Sleep_ML.csv").status_code == 404
    assert client.get("/static/NHANES_Sleep_ML.csv").status_code == 404
