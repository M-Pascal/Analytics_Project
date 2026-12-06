"""Candidate classifiers and SleepPredictor, which serves the saved model."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocessing import RANDOM_STATE
from src.validator import FEATURE_ORDER


def get_candidate_models():
    """Return the classifiers compared during training, by name."""
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1500),
        "Logistic Regression Balanced": LogisticRegression(
            max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1),
        "SVM RBF": SVC(C=3, kernel="rbf"),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE),
    }


def build_model_pipeline(preprocessor, classifier):
    """Join preprocessing and a classifier into one scikit-learn pipeline."""
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier),
    ])


class SleepPredictor:
    """Wrap the saved preprocessing + Random Forest pipeline."""

    def __init__(self, model_path):
        """Load the model from disk a single time, when the app starts."""
        self.model_path = Path(model_path)
        self.load_error = None
        self._model = None
        self._load_model()

    def _load_model(self):
        """Read the model file and check that it expects our features."""
        try:
            model = joblib.load(self.model_path)
        except FileNotFoundError:
            self.load_error = "The model file was not found."
            return
        except Exception:
            self.load_error = "The model file could not be loaded."
            return

        # The saved pipeline remembers the column names it was trained on
        expected = list(getattr(model, "feature_names_in_", []))
        if expected != FEATURE_ORDER:
            self.load_error = "The model expects different input features."
            return

        self._model = model

    @property
    def is_loaded(self):
        """True when the model is ready to make predictions."""
        return self._model is not None

    @property
    def classes(self):
        """Class names in the order used by predict_proba."""
        if not self.is_loaded:
            return []
        return [str(label) for label in self._model.classes_]

    def predict(self, record):
        """Return (predicted class, probability per class) for one record."""
        return self.predict_records([record])[0]

    def predict_records(self, records):
        """Return a (class, probabilities) tuple for each validated record.

        All records go to the model in one call, which is much faster than
        predicting them one at a time.
        """
        if not self.is_loaded:
            raise RuntimeError("The model is not loaded.")
        if not records:
            return []

        # Table with one row per record and the columns in the training order
        input_data = pd.DataFrame(records, columns=FEATURE_ORDER)

        # The pipeline does its own imputation, scaling and encoding
        labels = self._model.predict(input_data)
        has_probabilities = hasattr(self._model, "predict_proba")
        if has_probabilities:
            probability_rows = self._model.predict_proba(input_data)

        results = []
        for index, label in enumerate(labels):
            probabilities = {}
            if has_probabilities:
                for name, value in zip(self.classes, probability_rows[index]):
                    probabilities[name] = round(float(value), 4)
            results.append((str(label), probabilities))
        return results

    def predict_many(self, data):
        """Predict a whole DataFrame of records (used to check the model)."""
        if not self.is_loaded:
            raise RuntimeError("The model is not loaded.")
        return list(self._model.predict(data[FEATURE_ORDER]))
