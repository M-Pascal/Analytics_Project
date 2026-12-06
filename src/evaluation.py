"""Model comparison with grouped cross-validation and final test metrics."""
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from src.models import build_model_pipeline
from src.preprocessing import RANDOM_STATE

CV_FOLDS = 4


def compare_models(models, preprocessor, X_train, y_train, train_groups):
    """Return a table of grouped cross-validation scores, best model first."""
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True,
                              random_state=RANDOM_STATE)
    results = []
    for name, classifier in models.items():
        pipeline = build_model_pipeline(preprocessor, classifier)
        scores = cross_validate(
            pipeline, X_train, y_train, groups=train_groups, cv=cv,
            scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
            n_jobs=1)
        results.append({
            "Model": name,
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV Macro F1": scores["test_macro_f1"].mean(),
            "F1 SD": scores["test_macro_f1"].std(),
        })

    table = pd.DataFrame(results)
    table = table.sort_values("CV Macro F1", ascending=False)
    return table.reset_index(drop=True)


def evaluate_on_test(model, X_test, y_test):
    """Return the held-out test metrics for a fitted model."""
    predictions = model.predict(X_test)
    labels = sorted(y_test.unique())
    return {
        "predictions": predictions,
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "weighted_f1": f1_score(y_test, predictions, average="weighted"),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "report": classification_report(y_test, predictions,
                                        zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, predictions,
                                             labels=labels),
    }
