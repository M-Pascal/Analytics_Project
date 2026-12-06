"""Tests for the DataLoader class."""
import pytest

from src.data_loader import DataLoader
from tests.conftest import RAW_DATA_PATH

REQUIRED_COLUMNS = ["Gender", "Age", "Occupation", "Sleep Duration",
                    "Blood Pressure", "Sleep Disorder"]


def test_loads_dataset_with_required_columns():
    loader = DataLoader(RAW_DATA_PATH, REQUIRED_COLUMNS)
    data = loader.load()
    assert data.shape == (374, 13)
    assert set(REQUIRED_COLUMNS) <= set(data.columns)


def test_summary_reports_rows_and_missing_values():
    summary = DataLoader(RAW_DATA_PATH, REQUIRED_COLUMNS).summary()
    assert summary["rows"] == 374
    assert summary["columns"] == 13
    # pandas reads the text "None" (no disorder) as a missing value
    assert summary["missing_values"] == {"Sleep Disorder": 219}


def test_missing_file_raises_error(tmp_path):
    loader = DataLoader(tmp_path / "does_not_exist.csv")
    with pytest.raises(FileNotFoundError):
        loader.load()


def test_missing_required_column_raises_error(tmp_path):
    csv_path = tmp_path / "small.csv"
    csv_path.write_text("Age,Gender\n30,Male\n")
    loader = DataLoader(csv_path, ["Age", "Gender", "Sleep Disorder"])
    with pytest.raises(ValueError, match="Sleep Disorder"):
        loader.load()


def test_empty_file_raises_error(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("")
    with pytest.raises(ValueError):
        DataLoader(csv_path).load()
