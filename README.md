# SleepWise: Sleep Disorder Prediction Using Lifestyle and Health Data

Course: **04-638 Programming for Data Analytics**,
**Carnegie Mellon University Africa.**

**Live demo:** [https://analytics-project-cnzt.onrender.com/](https://analytics-project-cnzt.onrender.com/)

SleepWise is a Flask web application. A user answers 12 questions about themselves, their sleep, their activity and a few health measurements, and a saved **Random Forest** model compares the answers with people in the training data who were recorded as having **No Sleep Disorder**, **Insomnia** or **Sleep Apnea**.

The site has four pages: **Home**, **Self-Check** (one person), **Bulk Prediction** (upload a CSV or Excel file and get predictions for many people at once) and **Examples** (one click fills the Self-Check form with a real test-set person, so you can see an example prediction).

> **Disclaimer:** This self-check is an educational machine learning tool. It does not diagnose sleep disorders or replace professional medical evaluation.

> **Framework note:** The assignment prefers FastAPI or an instructor-approved alternative. This project uses **Flask**, so instructor approval may be required.

---

## 1. Dataset

| Item | Details |
|---|---|
| Name | Sleep Health and Lifestyle Dataset |
| File | `data/raw/Sleep_health_and_lifestyle_dataset.csv` |
| Source | Kaggle, "Sleep Health and Lifestyle Dataset" (Laksika Tharmalingam, 2023) |
| Size | 374 records, 13 columns |
| Target | `Sleep Disorder`: None (219), Sleep Apnea (78), Insomnia (77) |

The raw file stores the text **None** for people without a sleep disorder. pandas reads that text as a missing value, so the notebook relabels it **No Sleep Disorder**. `Blood Pressure` (for example `126/83`) is split into `Systolic BP` and `Diastolic BP`. `Person ID` is never used as a feature.

The dataset is small and partly synthetic in style: many people share identical answers, and 22 identical answer patterns have different labels.

## 2. Requirements

- Python **3.13** (tested with 3.13.15 on Windows 11)
- The packages in `requirements.txt`:

| Package | Version | Used for |
|---|---|---|
| flask | 3.1.3 | Web server and API |
| scikit-learn | **1.9.1** | Loading and running the saved model |
| pandas | 3.1.2 | Building the model input table |
| numpy | 2.5.5 | Required by pandas and scikit-learn |
| joblib | 1.6.0 | Loading the saved model |
| openpyxl | 3.1.5 | Reading Excel (.xlsx) files in Bulk Prediction |
| gunicorn | 23.0.0 | Production web server (Docker and hosting) |
| pytest | 9.2.0 | Automated tests |
| matplotlib, seaborn, ipykernel | 3.11.2, 0.13.2, 7.4.0 | Training notebook only |

**Model compatibility:** `models/final_model.pkl` was saved (with joblib) using **scikit-learn 1.9.1**. Use exactly this version, because saved model files are not guaranteed to load in other scikit-learn versions.

The frontend uses Bootstrap 5 and Bootstrap Icons. Both are stored locally in `app/static/vendor/`, so the site works without a CDN. Only the Google Font, the hero photo (from Unsplash) and the homepage videos (from YouTube) are loaded from the internet. If they cannot load, the page falls back to a system font and a moon icon.

## 3. Installation

From the project folder:

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Run the Application

```bash
python run.py
```

Open **http://127.0.0.1:5000** in a browser. Stop the server with `Ctrl+C`.

Alternative: `flask --app app.main run`.

| Page | Address |
|---|---|
| Home | http://127.0.0.1:5000/ |
| Self-Check | http://127.0.0.1:5000/self-check |
| Bulk Prediction | http://127.0.0.1:5000/bulk-prediction |
| Examples | http://127.0.0.1:5000/examples |

**Only one server can use port 5000.** If the page says the model is unavailable, or `/health` shows `"model_loaded": false`, check that no other copy of the app is already running, and that the packages from `requirements.txt` are installed in the environment you started it from. To use another port: `flask --app app.main run --port 5001`.

### Run with Docker

The `Dockerfile` packages the Flask app, the saved model, the data files the app reads at start-up and all Python dependencies into one image. Inside the container the app is served by **Gunicorn** instead of Flask's development server. The image uses Python 3.13, the same version the model was saved with. `.dockerignore` keeps the virtual environment, notebooks and caches out of the image.

Start Docker Desktop, then from the project folder:

```bash
# Build the image
docker build -t sleepwise:latest .

# Run it (one line, works in PowerShell and bash)
docker run -d --name sleepwise-app -p 127.0.0.1:5000:5000 --restart unless-stopped sleepwise:latest
```

Open **http://localhost:5000**. If port 5000 is already in use, map another host port: `-p 127.0.0.1:5001:5000`, then open http://localhost:5001.

| Command | Purpose |
|---|---|
| `docker ps` | Check that the container is running |
| `docker logs sleepwise-app` | Show the Gunicorn and app logs |
| `curl http://localhost:5000/health` | Check that the model loaded (`"model_loaded": true`) |
| `docker run --rm sleepwise:latest python -m pytest -q` | Run the test suite inside the image |
| `docker stop sleepwise-app` / `docker start sleepwise-app` | Stop / restart the app |
| `docker rm -f sleepwise-app` | Remove the container |

The container listens on the port in the `PORT` environment variable if one is set (as on hosting services such as Render), otherwise on 5000.

### Images and videos

| Where | Media | Source |
|---|---|---|
| Home, "Learn From Sleep Doctors" | Tips for better sleep | [Mayo Clinic on YouTube](https://www.youtube.com/watch?v=fjVA_mmFmxU) |
| Home, "Learn From Sleep Doctors" | Treatment options for insomnia (Nancy Foldvary-Schaefer, DO) | [Cleveland Clinic on YouTube](https://www.youtube.com/watch?v=7zVCJhWuRPI) |
| Home, "Learn From Sleep Doctors" | What happens to your body with obstructive sleep apnea? | [Mayo Clinic on YouTube](https://www.youtube.com/watch?v=kkfYLUR6lKc) |
| Self-Check and Examples, Health Measurements | `app/static/images/doctor_blood_pressure.jpg` | [Vitaly Gariev, Unsplash](https://unsplash.com/photos/NDOYHZ_98Rw) |
| Self-Check and Examples, Health Measurements | `app/static/images/smartwatch_heart_rate.jpg` | [Nik, Unsplash](https://unsplash.com/photos/BR8MqYyOPiU) |

The two photos are free under the [Unsplash License](https://unsplash.com/license) and are stored locally. The videos are embedded with YouTube's privacy-enhanced player (`youtube-nocookie.com`), and the list is `HOME_VIDEOS` in `app/main.py`.

## 5. Reproduce Model Training

The training code lives in `src/` and runs from the project folder with one command:

```bash
python -m src.pipeline
```

`src/pipeline.py` runs every step in order:

1. Load the raw data (`src/data_loader.py`).
2. Clean it and make the grouped 80/20 split (`src/preprocessing.py`).
3. Compare the seven candidate models with grouped 4-fold cross-validation (`src/models.py`, `src/evaluation.py`).
4. Refit the best model on all training data and evaluate it once on the test set.
5. Save the files.

It writes:

- `data/processed/train_preprocessed.csv` (284 records) and `data/processed/test_preprocessed.csv` (90 records)
- `models/final_model.pkl` and `models/model_metadata.json`

**Warning:** this overwrites the saved model files. To try it without touching them, run `python -m src.pipeline --processed-dir tmp/processed --model-dir tmp/models`.

`notebooks/exploratory_analysis.ipynb` contains the same steps together with the exploratory charts (distributions, class balance, age groups, correlations, model comparison, confusion matrix and feature importance).

## 6. API Endpoints

| Endpoint | Method | Purpose | Responses |
|---|---|---|---|
| `/` | GET | Homepage | 200 HTML |
| `/self-check` | GET | Self-Check questionnaire | 200 HTML |
| `/bulk-prediction` | GET | Bulk Prediction upload page | 200 HTML |
| `/examples` | GET | Example people that auto-fill the Self-Check form | 200 HTML |
| `/health` | GET | Application and model status | 200 healthy, 503 if the model did not load |
| `/predict` | POST | Validate answers and return a prediction for one person | 200 prediction, 400 invalid request, 500 unexpected error, 503 model unavailable |
| `/predict/bulk` | POST | Upload a CSV or Excel file and get a prediction for every valid row | 200 results, 400 file problem, 413 file over 5 MB, 500 unexpected error, 503 model unavailable |

Error responses never include stack traces or file paths. Unknown URLs return 404 and wrong methods (for example `GET /predict`) return 405, both as JSON.

### `/predict` request fields

All 12 fields are required. JSON field names are converted to the model's column names by `InputValidator`.

| JSON field | Model column | Type | Accepted values |
|---|---|---|---|
| `gender` | Gender | text | Female, Male |
| `age` | Age | whole number | 18 to 100 |
| `occupation` | Occupation | text | Accountant, Doctor, Engineer, Lawyer, Manager, Nurse, Sales Representative, Salesperson, Scientist, Software Engineer, Teacher |
| `sleep_duration` | Sleep Duration | number (hours) | 1 to 14 |
| `quality_of_sleep` | Quality of Sleep | whole number | 1 to 10 |
| `physical_activity_level` | Physical Activity Level | whole number (minutes/day) | 0 to 300 |
| `stress_level` | Stress Level | whole number | 1 to 10 |
| `bmi_category` | BMI Category | text | Normal, Normal Weight, Overweight, Obese |
| `heart_rate` | Heart Rate | whole number (bpm) | 40 to 200 |
| `daily_steps` | Daily Steps | whole number | 0 to 50000 |
| `systolic_bp` | Systolic BP | whole number (mmHg) | 70 to 250, must be higher than diastolic |
| `diastolic_bp` | Diastolic BP | whole number (mmHg) | 40 to 150 |

Text answers are matched without regard to letter case (`"male"` becomes `"Male"`). The dataset contains both `Normal` and `Normal Weight` as BMI categories, so the API accepts both. The website offers `Normal`, the more common one (195 vs 21 records).

Values that are valid but outside the range seen in the training data (for example age 22, when training ages were 27 to 59) still get a prediction. They also get a warning in the `warnings` list, because the model has not learned from people like them.

Every successful response also has a `recommendations` list: short lifestyle tips for values that look low or high by common adult health guidance (sleep under 7 or over 9 hours, sleep quality 5 or lower, stress 7 or higher, under 30 active minutes, under 5000 steps, resting heart rate over 100, blood pressure of 120/80 or higher or below 90/60, and an Overweight or Obese BMI category). They come from `build_recommendations()` in `src/pipeline.py` and are general advice, not medical advice. The website shows them under "What you can work on" and, instead of the full `warnings` list, a single short note that the result is less certain.

### `/predict/bulk`: bulk prediction from a file

Send the file as `multipart/form-data` in a field named **`file`**.

- **File types:** `.csv` or `.xlsx`, up to **1000 rows** and **5 MB**.
- **Columns:** the first row must contain the 12 column headers, in any order. Headers can use the dataset names (`Sleep Duration`, `Systolic BP`) or the API names (`sleep_duration`, `systolic_bp`). Extra columns, such as `Person ID`, are ignored for prediction and kept in the downloaded file.
- **Blood pressure:** a single `Blood Pressure` column like `126/83` is split automatically, so the original dataset file can be uploaded unchanged.
- **Template:** a ready-made file with three example people is at `app/static/files/sleepwise_bulk_template.csv`. The Bulk Prediction page has a **Download CSV Template** button.
- **Row checks:** every row is validated with the same rules as `/predict`. Invalid rows are reported with their spreadsheet row number and the reason, while valid rows are still predicted. A missing column, a wrong file type or too many rows rejects the whole file with HTTP 400.
- **Output format:** `?format=json` (the default) returns a summary plus one result per row. `?format=csv` returns the uploaded table with `Predicted Sleep Disorder`, one `Probability ...` column per class, and a `Notes` column added.

```bash
curl -X POST "http://127.0.0.1:5000/predict/bulk" -F "file=@app/static/files/sleepwise_bulk_template.csv"
curl -X POST "http://127.0.0.1:5000/predict/bulk?format=csv" -F "file=@data/raw/Sleep_health_and_lifestyle_dataset.csv" -o predictions.csv
```

Shortened JSON response for a file with one invalid row:

```json
{
  "summary": {"total_rows": 3, "predicted": 2, "invalid": 1,
              "class_counts": {"Insomnia": 0, "No Sleep Disorder": 2, "Sleep Apnea": 0}},
  "results": [
    {"row": 2, "status": "predicted", "prediction": "No Sleep Disorder",
     "probabilities": {"Insomnia": 0.0, "No Sleep Disorder": 0.992, "Sleep Apnea": 0.008}, "warnings": []},
    {"row": 3, "status": "invalid", "errors": {"age": "Age must be a number."}},
    {"row": 4, "status": "predicted", "prediction": "No Sleep Disorder", "probabilities": {"...": 0},
     "warnings": ["Age (22) is outside the range seen in the training data (27-59), so this prediction is less reliable."]}
  ],
  "disclaimer": "..."
}
```

Uploading the original 374-row dataset gives exactly the same predictions as calling the saved model directly, and an automated test checks this.

## 7. Example Requests

These responses were produced by the running application (`python run.py`) with `curl` from Git Bash.

### Health check

```bash
curl http://127.0.0.1:5000/health
```

```json
{"classes": ["Insomnia", "No Sleep Disorder", "Sleep Apnea"], "model": "Random Forest", "model_loaded": true, "status": "healthy"}
```

### Valid request 1: No Sleep Disorder

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
  -d '{"gender": "Male", "age": 30, "occupation": "Doctor", "sleep_duration": 7.9, "quality_of_sleep": 7, "physical_activity_level": 75, "stress_level": 6, "bmi_category": "Normal", "heart_rate": 70, "daily_steps": 8000, "systolic_bp": 120, "diastolic_bp": 80}'
```

```json
{
  "prediction": "No Sleep Disorder",
  "probabilities": {"Insomnia": 0.0, "No Sleep Disorder": 0.992, "Sleep Apnea": 0.008},
  "message": "Based on your answers, the model predicts no sleep disorder.",
  "recommendations": ["Your blood pressure (120/80) is higher than the normal level (below 120/80). Less salt, regular activity and a check-up with a doctor can help."],
  "warnings": [],
  "disclaimer": "This self-check is an educational machine learning tool. It does not diagnose sleep disorders or replace professional medical evaluation."
}
```

### Valid request 2: Insomnia

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
  -d '{"gender": "Male", "age": 44, "occupation": "Salesperson", "sleep_duration": 6.4, "quality_of_sleep": 6, "physical_activity_level": 45, "stress_level": 7, "bmi_category": "Overweight", "heart_rate": 72, "daily_steps": 6000, "systolic_bp": 135, "diastolic_bp": 90}'
```

```json
{
  "prediction": "Insomnia",
  "probabilities": {"Insomnia": 0.7597, "No Sleep Disorder": 0.0895, "Sleep Apnea": 0.1508},
  "message": "Based on your answers, the model predicts insomnia. Consider talking to a health professional about your sleep.",
  "recommendations": ["You sleep about 6.4 hours. Adults need at least 7 hours, so try a regular bedtime and a little more sleep each night.", "Your stress level is high. Regular exercise, relaxation or breathing exercises and talking to someone you trust can help lower it.", "Your blood pressure (135/90) is higher than the normal level (below 120/80). Less salt, regular activity and a check-up with a doctor can help.", "Your BMI category is above the normal range. Balanced meals and regular activity can help you reach a healthier weight."],
  "warnings": [],
  "disclaimer": "..."
}
```

### Valid request 3: Sleep Apnea

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
  -d '{"gender": "Female", "age": 52, "occupation": "Nurse", "sleep_duration": 6.1, "quality_of_sleep": 6, "physical_activity_level": 90, "stress_level": 8, "bmi_category": "Overweight", "heart_rate": 75, "daily_steps": 10000, "systolic_bp": 140, "diastolic_bp": 95}'
```

```json
{
  "prediction": "Sleep Apnea",
  "probabilities": {"Insomnia": 0.0927, "No Sleep Disorder": 0.0117, "Sleep Apnea": 0.8956},
  "message": "Based on your answers, the model predicts sleep apnea. Consider talking to a health professional about your sleep.",
  "recommendations": ["You sleep about 6.1 hours. Adults need at least 7 hours, so try a regular bedtime and a little more sleep each night.", "Your stress level is high. Regular exercise, relaxation or breathing exercises and talking to someone you trust can help lower it.", "Your blood pressure (140/95) is higher than the normal level (below 120/80). Less salt, regular activity and a check-up with a doctor can help.", "Your BMI category is above the normal range. Balanced meals and regular activity can help you reach a healthier weight."],
  "warnings": [],
  "disclaimer": "..."
}
```

### Invalid request (HTTP 400)

Age is text, the occupation is not in the training data, sleep quality is above 10 and diastolic blood pressure is missing:

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
  -d '{"gender": "Male", "age": "thirty", "occupation": "Pilot", "sleep_duration": 6.5, "quality_of_sleep": 11, "physical_activity_level": 45, "stress_level": 5, "bmi_category": "Normal", "heart_rate": 70, "daily_steps": 7000, "systolic_bp": 120}'
```

```json
{
  "error": "Some answers are missing or invalid.",
  "fields": {
    "age": "Age must be a number.",
    "diastolic_bp": "Diastolic blood pressure is required.",
    "occupation": "Occupation must be one of: Accountant, Doctor, Engineer, Lawyer, Manager, Nurse, Sales Representative, Salesperson, Scientist, Software Engineer, Teacher.",
    "quality_of_sleep": "Quality of sleep must be between 1 and 10."
  }
}
```

In Windows PowerShell, use `curl.exe` (not `curl`), or:

```powershell
$body = '{"gender": "Male", "age": 30, "occupation": "Doctor", "sleep_duration": 7.9, "quality_of_sleep": 7, "physical_activity_level": 75, "stress_level": 6, "bmi_category": "Normal", "heart_rate": 70, "daily_steps": 8000, "systolic_bp": 120, "diastolic_bp": 80}'
Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method Post -ContentType "application/json" -Body $body
```

## 8. Automated Tests

```bash
python -m pytest -v
```

There are **51 tests** in six files. The files `test_pipeline.py`, `test_data_loader.py`, `test_validator.py`, `test_predictor.py` and `test_bulk_prediction.py` test our own classes and functions directly. API tests use Flask's test client.

| File | What it tests |
|---|---|
| `tests/test_pipeline.py` | Cleaning (target filled, blood pressure split); feature order; grouped split (284/90, no shared answer patterns, same rows as the saved files); preprocessor output; the 7 candidate models and test evaluation; a full `run_training_pipeline()` run in a temporary folder that reproduces `model_metadata.json` exactly |
| `tests/test_data_loader.py` | Dataset loading (374 x 13), required-column check, missing file, empty file, summary |
| `tests/test_validator.py` | Valid answers, case-insensitive choices, missing answers, invalid numbers and categories, blood pressure rule, out-of-training-range warnings, and that the validation rules match the dataset |
| `tests/test_predictor.py` | Model loading and classes; predictions identical to the direct pipeline for all 90 test records; test accuracy and macro F1 equal the metadata; probabilities sum to 1; identical output after saving and reloading the model; missing model file; `PredictionService` responses |
| `tests/test_api.py` | `/`, `/self-check`, `/examples` (6 example cards, each a valid test-set person, 2 per class), recommendations for low or high values and none for healthy values, `/health` (loaded and missing model), `/predict` valid, invalid, non-JSON, broken JSON and wrong method |
| `tests/test_bulk_prediction.py` | Header name conversion; the template file; partly invalid files; the 374-row dataset gives the same predictions as the model; wrong file type, missing columns, broken Excel and too many rows; CSV and Excel uploads through `/predict/bulk`; CSV download that keeps the original values; missing file; the Bulk Prediction page |

**Last run** (Python 3.13.15, with the package versions from `requirements.txt`): `51 passed`.

## 9. Project Structure

```text
Analytics_Project/
├── data/
│   ├── raw/                   Sleep_health_and_lifestyle_dataset.csv
│   └── processed/             train_preprocessed.csv, test_preprocessed.csv
├── notebooks/
│   └── exploratory_analysis.ipynb   EDA, model comparison and evaluation charts
├── src/
│   ├── __init__.py
│   ├── data_loader.py         DataLoader: read and check CSV files
│   ├── validator.py           InputValidator and the validation rules
│   ├── preprocessing.py       Cleaning, grouped train/test split, preprocessor
│   ├── models.py              Candidate classifiers and SleepPredictor
│   ├── evaluation.py          Grouped cross-validation and test metrics
│   └── pipeline.py            Training pipeline (python -m src.pipeline),
│                              PredictionService and BulkPredictionService
├── models/
│   ├── final_model.pkl        Saved preprocessing + Random Forest pipeline
│   └── model_metadata.json    Features, classes and test metrics
├── app/
│   ├── main.py                Flask app: pages and the prediction API
│   ├── templates/             base, index, self_check, bulk_prediction, examples,
│   │                          _self_check_form (shared form)
│   └── static/                css/, js/ (self_check, bulk_prediction, examples),
│                              files/ (CSV template), images/, vendor/ (Bootstrap)
├── tests/
│   ├── test_pipeline.py       Training code tests
│   ├── conftest.py            Shared test fixtures
│   └── test_api.py, test_bulk_prediction.py, test_data_loader.py,
│       test_predictor.py, test_validator.py
├── requirements.txt
├── Dockerfile                 Container image: Python 3.13 + Gunicorn
├── .dockerignore              Files left out of the image
├── README.md
├── run.py                     Starts the web app: python run.py
└── pytest.ini                 Tells pytest where the project code is
```

## 10. Object-Oriented Design

```mermaid
classDiagram
    class DataLoader {
        +file_path
        +required_columns
        +data
        +load() DataFrame
        +summary() dict
    }
    class InputValidator {
        +numeric_limits
        +training_ranges
        +category_choices
        +validate(data) tuple
        -_check_number(field, value)
        -_check_choice(field, value)
        -_check_training_range(field, value)
    }
    class SleepPredictor {
        +model_path
        +load_error
        -_model
        +is_loaded bool
        +classes list
        +predict(record) tuple
        +predict_records(records) list
        +predict_many(data) list
    }
    class PredictionService {
        +validator
        +predictor
        +predict(data) tuple
    }
    class BulkPredictionService {
        +validator
        +predictor
        +max_rows
        +read_file(filename, bytes) DataFrame
        +prepare_columns(table) DataFrame
        +predict_file(filename, bytes) tuple
        +results_to_csv(table, results) str
    }
    PredictionService o-- InputValidator : uses
    PredictionService o-- SleepPredictor : uses
    BulkPredictionService o-- InputValidator : uses
    BulkPredictionService o-- SleepPredictor : uses
```

Request flow (one person): browser form → `self_check.js` (`fetch`) → `POST /predict` in `app/main.py` → `PredictionService.predict()` → `InputValidator.validate()` → `SleepPredictor.predict()` → saved scikit-learn pipeline → JSON response → result card.

Request flow (bulk): file upload → `bulk_prediction.js` (`fetch` with `FormData`) → `POST /predict/bulk` → `BulkPredictionService.predict_file()` → `read_file()` and `prepare_columns()` → `InputValidator.validate()` for each row → `SleepPredictor.predict_records()` (all valid rows in one model call) → JSON summary and table, or a CSV download.

| Class | Responsibility | Constructor and attributes |
|---|---|---|
| `DataLoader` | Read a CSV, check that it exists and has the required columns, summarise it | `file_path`, `required_columns`, `data` |
| `InputValidator` | Check every answer (required, type, range, allowed choice), convert friendly field names to model columns, warn about values outside the training data | `numeric_limits`, `training_ranges`, `category_choices` |
| `SleepPredictor` | Load the model once, check its expected features, build the one-row DataFrame and return the class and probabilities | `model_path`, `load_error`, private `_model` |
| `PredictionService` | Coordinate validation and prediction, choose the HTTP status and build a consistent response | `validator`, `predictor` |
| `BulkPredictionService` | Read an uploaded CSV/Excel file, match its headers to the model fields, validate each row, predict the valid rows together and build the summary and the downloadable CSV | `validator`, `predictor`, `max_rows` |

- **Encapsulation:** the model is stored in the private attribute `_model`. Other code can only use it through `predict()`, `predict_many()` and the read-only properties `is_loaded` and `classes`. The validator's helper methods (`_check_number`, `_check_choice`, `_check_training_range`) are internal.
- **Composition:** `PredictionService` and `BulkPredictionService` each receive an `InputValidator` and a `SleepPredictor` in their constructors and delegate to them. In `app/main.py` both services share the same two objects, so a single-person request and a file upload use exactly the same validation rules and the same loaded model. No inheritance is used anywhere.
- **Why this helps maintenance:**
  - Each class has one job. Changing a validation rule touches only `validator.py`.
  - Swapping in a retrained model needs no changes to the routes.
  - Each class can be tested on its own, as the test files do.

## 11. Python Fundamentals and Data Structures

| Concept | Where it is used |
|---|---|
| Variables and expressions | Range checks such as `number < minimum or number > maximum` in `validator.py` |
| Conditionals | Validation rules, the blood-pressure rule, choosing the HTTP status in `PredictionService` |
| Loops | Looping over every field in `InputValidator.validate()`, over every uploaded row in `BulkPredictionService._check_rows()`, and splitting `Blood Pressure` values in `prepare_columns()` |
| Functions | `clean_data()`, `split_features_target()` and `build_preprocessor()` in `src/preprocessing.py`; `compare_models()` and `evaluate_on_test()` in `src/evaluation.py`; `run_training_pipeline()`, `to_field_name()` and `clean_cell()` in `src/pipeline.py`; `load_metadata()` in `app/main.py` |
| Exception handling | `try/except` around reading the CSV, the metadata JSON and the model file, and around prediction |
| File handling | `open()` + `json.load()` for `model_metadata.json`; `joblib.load()` for the model; `pd.read_csv()` in `DataLoader`; reading uploaded CSV/Excel files from memory and returning a CSV file in Bulk Prediction |

Three data-structure choices:

1. **Sets for allowed categories** (`CATEGORY_CHOICES` in `validator.py`). A set is the natural type for "the allowed answers": order does not matter, there are no duplicates, and membership checks are fast. A set difference in `DataLoader.load()` (`set(required) - set(columns)`) finds every missing column in one step.
2. **Tuples for fixed limits** (`NUMERIC_LIMITS`, for example `"age": (18, 100, True)`). Each rule is a small fixed record of minimum, maximum and whole-number flag that should never change while the app runs, and a tuple cannot be modified by accident. `validate()` also returns a tuple `(record, errors, warnings)`, so the caller unpacks three results in one line.
3. **A list for feature order and dictionaries for records.** The model must receive its 12 columns in the exact training order, so `FEATURE_ORDER` is a list. `SleepPredictor` checks it against `model.feature_names_in_` at start-up. Answers, error messages and probabilities are dictionaries keyed by field or class name, which convert directly to the JSON response. `FIELD_TO_COLUMN` maps friendly names like `sleep_duration` to model names like `Sleep Duration`.

## 12. Model Comparison and Evaluation

The notebook splits the data **by identical answer pattern** (grouped split, 284 train / 90 test), so identical people never appear on both sides. Models were compared with 4-fold grouped cross-validation on the training data only.

| Model | CV accuracy | CV macro F1 | Macro F1 SD |
|---|---|---|---|
| **Random Forest** (selected) | 0.887 | **0.840** | 0.029 |
| SVM (RBF) | 0.887 | 0.839 | 0.043 |
| Logistic Regression | 0.884 | 0.839 | 0.039 |
| Logistic Regression (balanced) | 0.880 | 0.835 | 0.041 |
| Extra Trees | 0.877 | 0.833 | 0.043 |
| Gradient Boosting | 0.877 | 0.806 | 0.081 |
| Dummy (most frequent) | 0.595 | 0.249 | 0.002 |

The top five models are within 0.01 macro F1 of each other, which is well within the fold-to-fold variation.

**Held-out test set (90 records, used once):**

| Metric | Value |
|---|---|
| Accuracy | 0.9333 |
| Macro F1 | 0.9031 |
| Weighted F1 | 0.9332 |
| Balanced accuracy | 0.9017 |

| Class | Precision | Recall | F1 | Test records |
|---|---|---|---|---|
| Insomnia | 0.94 | 0.91 | 0.93 | 34 |
| No Sleep Disorder | 0.94 | 0.96 | 0.95 | 50 |
| Sleep Apnea | 0.83 | 0.83 | 0.83 | **6** |

These values were re-checked against the saved model: `tests/test_predictor.py` reloads `models/final_model.pkl`, predicts the saved test file and confirms the accuracy and macro F1 match `model_metadata.json`. `tests/test_pipeline.py` re-runs the whole training pipeline and confirms it reproduces the same metadata.

## 13. Limitations and Ethical Considerations

- **Small dataset.**
  - The data has only 374 records. Only 6 Sleep Apnea cases ended up in the test set, so the Sleep Apnea scores rest on very few examples and the test scores could change noticeably with a different split.
  - Many records share identical answers, and 22 identical answer patterns carry different labels. This label noise limits what any model can learn.
- **Narrow population.**
  - Training ages are 27 to 59, there are only 11 occupations, and there is no "Underweight" BMI category.
  - Results for people outside these ranges are less reliable. The app warns about out-of-range numbers, but it can only offer the 11 occupations.
- **Not a questionnaire-only tool.** The model was trained with heart rate and blood pressure, so the Self-Check asks for real measurements. The app never fills in missing measurements with made-up values.
- **Not a diagnosis.**
  - The labels come from the dataset, not from verified clinical diagnoses.
  - Probabilities show how similar the answers are to each group in the training data, not a person's medical risk.
  - The site gives no treatment advice and shows the disclaimer on every result.
- **Privacy.** Answers and uploaded files are only used to compute the response; the app does not store them.
- **Possible bias.** Occupation and gender are inputs. If the dataset's groups are unevenly represented, predictions may differ unfairly between groups. A larger, more diverse and clinically labelled dataset would be needed for any real-world use.

### **AI Disclosure**
I used artificial intelligence tools to support background research, brainstorm the project idea, and
review the grammar and clarity of project writing and documentation.

### **Done by:**
. pmugisha
