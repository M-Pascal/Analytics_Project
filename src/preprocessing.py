"""Data cleaning, train/test split and the preprocessing pipeline."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Fixed random seed so every run gives the same split
RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET = "Sleep Disorder"
ID_COLUMN = "Person ID"
NO_DISORDER = "No Sleep Disorder"


def clean_data(raw_data):
    """Return a cleaned copy of the raw Sleep Health and Lifestyle data.

    Text is trimmed, the missing target (the word "None" in the file) becomes
    "No Sleep Disorder" and "Blood Pressure" is split into two numbers.
    """
    clean = raw_data.copy()
    for column in clean.select_dtypes(exclude="number").columns:
        clean[column] = clean[column].astype("string").str.strip()

    clean[TARGET] = clean[TARGET].fillna(NO_DISORDER)

    # "126/83" becomes Systolic BP 126 and Diastolic BP 83
    pressure = clean["Blood Pressure"].str.split("/", expand=True)
    clean["Systolic BP"] = pd.to_numeric(pressure[0], errors="coerce")
    clean["Diastolic BP"] = pd.to_numeric(pressure[1], errors="coerce")
    return clean.drop(columns=["Blood Pressure"])


def split_features_target(clean_data_frame):
    """Return (features, target, groups) from the cleaned data.

    Rows with identical answers share a group, so they are never split
    between training and test data.
    """
    feature_columns = []
    for column in clean_data_frame.columns:
        if column not in [ID_COLUMN, TARGET]:
            feature_columns.append(column)

    features = clean_data_frame[feature_columns].copy()
    target = clean_data_frame[TARGET].copy()
    groups = pd.util.hash_pandas_object(features, index=False)
    return features, target, groups


def grouped_train_test_split(features, target, groups):
    """Split 80/20 so identical answer patterns stay on one side."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE,
                                 random_state=RANDOM_STATE)
    train_index, test_index = next(splitter.split(features, target,
                                                  groups=groups))
    return {
        "X_train": features.iloc[train_index].copy(),
        "X_test": features.iloc[test_index].copy(),
        "y_train": target.iloc[train_index].copy(),
        "y_test": target.iloc[test_index].copy(),
        "train_groups": groups.iloc[train_index],
    }


def save_split(clean_data_frame, split, processed_dir):
    """Save the cleaned train and test rows (not yet encoded or scaled)."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_path = processed_dir / "train_preprocessed.csv"
    test_path = processed_dir / "test_preprocessed.csv"
    clean_data_frame.loc[split["X_train"].index].to_csv(train_path,
                                                        index=False)
    clean_data_frame.loc[split["X_test"].index].to_csv(test_path,
                                                       index=False)
    return train_path, test_path


def build_preprocessor(training_features):
    """Median-impute and scale numbers, impute and one-hot encode text."""
    numeric_features = training_features.select_dtypes(
        include="number").columns.tolist()
    categorical_features = training_features.select_dtypes(
        exclude="number").columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore",
                                  sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ], sparse_threshold=0)
