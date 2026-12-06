"""DataLoader: reads a CSV dataset and checks that it has the right columns."""
from pathlib import Path

import pandas as pd


class DataLoader:
    """Load a CSV file, check its columns and describe its contents."""

    def __init__(self, file_path, required_columns=None):
        """Store the file location and the columns the file must contain."""
        self.file_path = Path(file_path)
        self.required_columns = list(required_columns or [])
        self.data = None

    def load(self):
        """Read the CSV file and return it as a DataFrame."""
        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path.name}")

        try:
            data = pd.read_csv(self.file_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            raise ValueError(f"Could not read {self.file_path.name}: "
                             f"{error}") from error

        # A set difference finds every required column that is missing
        missing = set(self.required_columns) - set(data.columns)
        if missing:
            raise ValueError("Missing required columns: "
                             + ", ".join(sorted(missing)))

        self.data = data
        return data

    def summary(self):
        """Return the number of rows and columns and the missing values."""
        if self.data is None:
            self.load()

        missing_values = {}
        for column in self.data.columns:
            count = int(self.data[column].isna().sum())
            if count > 0:
                missing_values[column] = count

        return {
            "rows": len(self.data),
            "columns": len(self.data.columns),
            "column_names": list(self.data.columns),
            "missing_values": missing_values,
        }
