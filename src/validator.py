"""InputValidator: checks Self-Check answers before they reach the model."""
import math

# Column order used when the model was trained (a list keeps the order)
FEATURE_ORDER = [
    "Gender",
    "Age",
    "Occupation",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Heart Rate",
    "Daily Steps",
    "Systolic BP",
    "Diastolic BP",
]

# Friendly JSON field name -> column name expected by the model
FIELD_TO_COLUMN = {
    "gender": "Gender",
    "age": "Age",
    "occupation": "Occupation",
    "sleep_duration": "Sleep Duration",
    "quality_of_sleep": "Quality of Sleep",
    "physical_activity_level": "Physical Activity Level",
    "stress_level": "Stress Level",
    "bmi_category": "BMI Category",
    "heart_rate": "Heart Rate",
    "daily_steps": "Daily Steps",
    "systolic_bp": "Systolic BP",
    "diastolic_bp": "Diastolic BP",
}

# Accepted limits as (minimum, maximum, whole_number_only) tuples
NUMERIC_LIMITS = {
    "age": (18, 100, True),
    "sleep_duration": (1, 14, False),
    "quality_of_sleep": (1, 10, True),
    "physical_activity_level": (0, 300, True),
    "stress_level": (1, 10, True),
    "heart_rate": (40, 200, True),
    "daily_steps": (0, 50000, True),
    "systolic_bp": (70, 250, True),
    "diastolic_bp": (40, 150, True),
}

# Smallest and largest values in the training data, as (minimum, maximum)
TRAINING_RANGES = {
    "age": (27, 59),
    "sleep_duration": (5.8, 8.5),
    "quality_of_sleep": (4, 9),
    "physical_activity_level": (30, 90),
    "stress_level": (3, 8),
    "heart_rate": (65, 86),
    "daily_steps": (3000, 10000),
    "systolic_bp": (115, 142),
    "diastolic_bp": (75, 95),
}

# Categories the model saw during training (sets give fast membership checks)
CATEGORY_CHOICES = {
    "gender": {"Female", "Male"},
    "occupation": {
        "Accountant", "Doctor", "Engineer", "Lawyer", "Manager", "Nurse",
        "Sales Representative", "Salesperson", "Scientist",
        "Software Engineer", "Teacher",
    },
    "bmi_category": {"Normal", "Normal Weight", "Overweight", "Obese"},
}

# Readable names used in error and warning messages
FIELD_LABELS = {
    "gender": "Gender",
    "age": "Age",
    "occupation": "Occupation",
    "sleep_duration": "Sleep duration",
    "quality_of_sleep": "Quality of sleep",
    "physical_activity_level": "Physical activity",
    "stress_level": "Stress level",
    "bmi_category": "BMI category",
    "heart_rate": "Heart rate",
    "daily_steps": "Daily steps",
    "systolic_bp": "Systolic blood pressure",
    "diastolic_bp": "Diastolic blood pressure",
}


class InputValidator:
    """Check that each answer is present, has the right type and range."""

    def __init__(self):
        """Keep the validation rules as instance attributes."""
        self.numeric_limits = NUMERIC_LIMITS
        self.training_ranges = TRAINING_RANGES
        self.category_choices = CATEGORY_CHOICES

    def validate(self, data):
        """Return (record, errors, warnings) for one set of answers.

        record uses the model's column names, errors maps each bad field to
        a message, and warnings lists values outside the training data.
        """
        if not isinstance(data, dict):
            return {}, {"request": "Send the answers as a JSON object."}, []

        record = {}
        errors = {}
        warnings = []

        for field in self.numeric_limits:
            value, message = self._check_number(field, data.get(field))
            if message:
                errors[field] = message
            else:
                record[FIELD_TO_COLUMN[field]] = value
                warning = self._check_training_range(field, value)
                if warning:
                    warnings.append(warning)

        for field in self.category_choices:
            value, message = self._check_choice(field, data.get(field))
            if message:
                errors[field] = message
            else:
                record[FIELD_TO_COLUMN[field]] = value

        # Blood pressure is only valid when the top number is the larger one
        if "systolic_bp" not in errors and "diastolic_bp" not in errors:
            if record["Systolic BP"] <= record["Diastolic BP"]:
                errors["systolic_bp"] = ("Systolic blood pressure must be "
                                         "higher than diastolic.")

        if errors:
            return {}, errors, []
        return record, errors, warnings

    def _check_number(self, field, value):
        """Return (number, None) for a valid value or (None, error message)."""
        minimum, maximum, whole_number = self.numeric_limits[field]
        label = FIELD_LABELS[field]

        if value is None or value == "":
            return None, f"{label} is required."

        # True and False are numbers in Python, but not valid answers here
        if isinstance(value, bool):
            return None, f"{label} must be a number."

        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"{label} must be a number."

        if not math.isfinite(number):
            return None, f"{label} must be a number."
        if whole_number and not number.is_integer():
            return None, f"{label} must be a whole number."
        if number < minimum or number > maximum:
            return None, (f"{label} must be between {minimum} "
                          f"and {maximum}.")

        if whole_number:
            return int(number), None
        return number, None

    def _check_choice(self, field, value):
        """Return (choice, None) for an allowed option or (None, message)."""
        label = FIELD_LABELS[field]
        choices = self.category_choices[field]

        if value is None or str(value).strip() == "":
            return None, f"{label} is required."

        # Match the answer to an allowed option, ignoring letter case
        typed = str(value).strip().lower()
        for choice in choices:
            if choice.lower() == typed:
                return choice, None

        options = ", ".join(sorted(choices))
        return None, f"{label} must be one of: {options}."

    def _check_training_range(self, field, value):
        """Return a warning when a value is outside the training data range."""
        low, high = self.training_ranges[field]
        if low <= value <= high:
            return None
        return (f"{FIELD_LABELS[field]} ({value}) is outside the range seen "
                f"in the training data ({low}-{high}), so this prediction "
                "is less reliable.")
