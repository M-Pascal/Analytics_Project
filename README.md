# SleepWise: Sleep Disorder Prediction Using Lifestyle and Health Data

Final project for **04-638 Programming for Data Analytics**, Carnegie Mellon University Africa.

SleepWise is a Flask web application. A user answers 12 questions about themselves, their sleep, their activity and a few health measurements, and a saved **Random Forest** model compares the answers with people in the training data who were recorded as having **No Sleep Disorder**, **Insomnia** or **Sleep Apnea**.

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
| pytest | 9.2.0 | Automated tests |
| matplotlib, seaborn, ipykernel | 3.11.2, 0.13.2, 7.4.0 | Training notebook only |

**Model compatibility:** `models/best_sleep_disorder_model.joblib` was saved with **scikit-learn 1.9.1**. Use exactly this version, because joblib model files are not guaranteed to load in other scikit-learn versions.

The frontend uses Bootstrap 5 and Bootstrap Icons. Both are stored locally in `static/vendor/`, so the site works without a CDN. Only the Google Font and the hero photo (from Unsplash) are loaded from the internet. If they cannot load, the page falls back to a system font and a moon icon.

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

Alternative: `flask --app app run`.

The model is loaded **once**, when the app starts (`create_app()` in `app.py`). It is never retrained by the app.

## 5. Reproduce Model Training

The model was trained in `notebooks/Sleep_Health_Lifestyle_Training.ipynb`. Run the notebook from top to bottom with Jupyter or VS Code, from the `notebooks/` folder. It reads `data/raw/` and writes:

- `data/processed/train_preprocessed.csv` (284 records) and `data/processed/test_preprocessed.csv` (90 records)
- `models/best_sleep_disorder_model.joblib` and `models/model_metadata.json`

**Warning:** running the notebook overwrites the saved model files.

## 6. API Endpoints

| Endpoint | Method | Purpose | Responses |
|---|---|---|---|
| `/` | GET | Homepage | 200 HTML |
| `/self-check` | GET | Self-Check questionnaire | 200 HTML |
| `/health` | GET | Application and model status | 200 healthy, 503 if the model did not load |
| `/predict` | POST | Validate answers and return a prediction | 200 prediction, 400 invalid request, 500 unexpected error, 503 model unavailable |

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
  "message": "Your answers are most similar to people in the dataset who had no sleep disorder recorded.",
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
  "message": "Your answers are most similar to people in the dataset who were recorded with insomnia.",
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
  "message": "Your answers are most similar to people in the dataset who were recorded with sleep apnea.",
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

There are **29 tests** in four files. Test files that check our own classes directly are `test_data_loader.py`, `test_validator.py` and `test_predictor.py`. API tests use Flask's test client.

| File | What it tests |
|---|---|
| `tests/test_data_loader.py` | Dataset loading (374 x 13), required-column check, missing file, empty file, summary |
| `tests/test_validator.py` | Valid answers, case-insensitive choices, missing answers, invalid numbers and categories, blood pressure rule, out-of-training-range warnings, and that the validation rules match the dataset |
| `tests/test_predictor.py` | Model loading and classes; predictions identical to the direct pipeline for all 90 test records; test accuracy and macro F1 equal the metadata; probabilities sum to 1; identical output after saving and reloading the model; missing model file; `PredictionService` responses |
| `tests/test_api.py` | `/`, `/self-check`, `/health` (loaded and missing model), `/predict` valid, invalid, non-JSON, broken JSON and wrong method |

**Last run** (Python 3.13.15, fresh virtual environment created from `requirements.txt`): `29 passed`.

## 9. Project Structure

```text
Analytics_Project/
├── app.py                     Flask app: routes, start-up, error handlers
├── run.py                     Starts the development server
├── requirements.txt
├── pytest.ini
├── README.md
├── data/
│   ├── raw/                   Sleep_health_and_lifestyle_dataset.csv
│   └── processed/             train_preprocessed.csv, test_preprocessed.csv
├── notebooks/
│   └── Sleep_Health_Lifestyle_Training.ipynb
├── models/
│   ├── best_sleep_disorder_model.joblib
│   └── model_metadata.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py         DataLoader
│   ├── validator.py           InputValidator and the validation rules
│   ├── predictor.py           SleepPredictor
│   └── prediction_service.py  PredictionService
├── templates/                 base.html, index.html, self_check.html
├── static/
│   ├── css/style.css
│   ├── js/self_check.js       Form checks and fetch() call to /predict
│   └── vendor/                Bootstrap 5 and Bootstrap Icons
└── tests/                     conftest.py and the four test files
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
        +predict_many(data) list
    }
    class PredictionService {
        +validator
        +predictor
        +predict(data) tuple
    }
    PredictionService o-- InputValidator : uses
    PredictionService o-- SleepPredictor : uses
```

Request flow: browser form → `self_check.js` (`fetch`) → `POST /predict` in `app.py` → `PredictionService.predict()` → `InputValidator.validate()` → `SleepPredictor.predict()` → saved scikit-learn pipeline → JSON response → result card.

| Class | Responsibility | Constructor and attributes |
|---|---|---|
| `DataLoader` | Read a CSV, check that it exists and has the required columns, summarise it | `file_path`, `required_columns`, `data` |
| `InputValidator` | Check every answer (required, type, range, allowed choice), convert friendly field names to model columns, warn about values outside the training data | `numeric_limits`, `training_ranges`, `category_choices` |
| `SleepPredictor` | Load the model once, check its expected features, build the one-row DataFrame and return the class and probabilities | `model_path`, `load_error`, private `_model` |
| `PredictionService` | Coordinate validation and prediction, choose the HTTP status and build a consistent response | `validator`, `predictor` |

- **Encapsulation:** the model is stored in the private attribute `_model`. Other code can only use it through `predict()`, `predict_many()` and the read-only properties `is_loaded` and `classes`. The validator's helper methods (`_check_number`, `_check_choice`, `_check_training_range`) are internal.
- **Composition:** `PredictionService` receives an `InputValidator` and a `SleepPredictor` in its constructor and delegates to them. It does not inherit from them, and no inheritance is used anywhere.
- **Why this helps maintenance:**
  - Each class has one job. Changing a validation rule touches only `validator.py`.
  - Swapping in a retrained model needs no changes to the routes.
  - Each class can be tested on its own, as the test files do.

## 11. Python Fundamentals and Data Structures

| Concept | Where it is used |
|---|---|
| Variables and expressions | Range checks such as `number < minimum or number > maximum` in `validator.py` |
| Conditionals | Validation rules, the blood-pressure rule, choosing the HTTP status in `PredictionService` |
| Loops | Looping over every field in `InputValidator.validate()`, building the probability dictionary in `SleepPredictor.predict()` |
| Functions | `load_metadata()` and `count_dataset_rows()` in `app.py` |
| Exception handling | `try/except` around reading the CSV, the metadata JSON and the model file, and around prediction |
| File handling | `open()` + `json.load()` for `model_metadata.json`; `joblib.load()` for the model; `pd.read_csv()` in `DataLoader` |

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

These values were re-checked against the saved model: `tests/test_predictor.py` reloads `best_sleep_disorder_model.joblib`, predicts the saved test file and confirms the accuracy and macro F1 match `model_metadata.json`.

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
- **Privacy.** Answers are only used to compute the response; the app does not store them.
- **Possible bias.** Occupation and gender are inputs. If the dataset's groups are unevenly represented, predictions may differ unfairly between groups. A larger, more diverse and clinically labelled dataset would be needed for any real-world use.


### **Done by:**
. pmugisha
