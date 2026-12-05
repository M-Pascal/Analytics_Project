const form = document.getElementById("selfCheckForm");
const submitButton = document.getElementById("submitButton");
const submitSpinner = document.getElementById("submitSpinner");
const submitText = document.getElementById("submitText");
const formError = document.getElementById("formError");
const resultSection = document.getElementById("resultSection");

const NUMBER_FIELDS = {
    age: { min: 18, max: 85 },
    sleep_hours: { min: 1, max: 12 },
};
const CHOICE_FIELDS = [
    "sex",
    "smoked_100_cigarettes",
    "alcohol_12_drinks",
    "vigorous_work",
    "vigorous_recreation",
    "moderate_recreation",
];
const SKIPPED = "skip";

// Fill every Yes/No question with the same answer options
document.querySelectorAll("select.yes-no").forEach((select) => {
    select.innerHTML = `
        <option value="" selected disabled>Choose...</option>
        <option value="Yes">Yes</option>
        <option value="No">No</option>
        <option value="${SKIPPED}">Prefer not to say</option>`;
});

function setFieldError(field, hasError) {
    field.classList.toggle("is-invalid", hasError);
}

function validateForm() {
    let isValid = true;

    for (const [name, range] of Object.entries(NUMBER_FIELDS)) {
        const field = form.elements[name];
        const value = Number(field.value);
        const badValue = field.value.trim() === "" || !Number.isInteger(value)
            || value < range.min || value > range.max;
        setFieldError(field, badValue);
        if (badValue) isValid = false;
    }

    for (const name of CHOICE_FIELDS) {
        const field = form.elements[name];
        const badValue = field.value === "";
        setFieldError(field, badValue);
        if (badValue) isValid = false;
    }

    return isValid;
}

function collectAnswers() {
    const answers = {
        age: Number(form.elements.age.value),
        sleep_hours: Number(form.elements.sleep_hours.value),
    };
    // "Prefer not to say" is sent as null, which the model treats as missing
    for (const name of CHOICE_FIELDS) {
        const value = form.elements[name].value;
        answers[name] = value === SKIPPED ? null : value;
    }
    return answers;
}

function setLoading(isLoading) {
    submitButton.disabled = isLoading;
    submitSpinner.classList.toggle("d-none", !isLoading);
    submitText.textContent = isLoading ? "Analyzing..." : "Analyze My Sleep Health";
}

function showError(message) {
    formError.textContent = message;
    formError.classList.remove("d-none");
}

function showResult(result) {
    const percent = (result.probability * 100).toFixed(1);
    const thresholdPercent = Math.round(result.threshold * 100);
    const isHigher = result.prediction === 1;

    document.getElementById("resultLabel").textContent = result.label;
    document.getElementById("resultMessage").textContent = result.message;
    document.getElementById("probabilityText").textContent = `${percent}%`;
    document.getElementById("probabilityFill").style.width = `${percent}%`;
    document.getElementById("probabilityBar").setAttribute("aria-valuenow", percent);
    document.getElementById("thresholdMarker").style.left = `${thresholdPercent}%`;
    document.getElementById("thresholdNote").textContent =
        `Results at or above ${thresholdPercent}% (the model's decision threshold) `
        + "are shown as a higher estimated likelihood.";

    const card = resultSection.querySelector(".result-card");
    card.classList.toggle("result-higher", isHigher);
    card.classList.toggle("result-lower", !isHigher);
    document.getElementById("resultIcon").innerHTML = isHigher
        ? '<i class="bi bi-exclamation-circle" aria-hidden="true"></i>'
        : '<i class="bi bi-check-circle" aria-hidden="true"></i>';

    form.classList.add("d-none");
    resultSection.classList.remove("d-none");
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    formError.classList.add("d-none");

    if (!validateForm()) {
        showError("Please answer every question with a valid value.");
        return;
    }

    setLoading(true);
    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(collectAnswers()),
        });
        const result = await response.json();

        if (!response.ok) {
            // Highlight the fields the server rejected
            for (const name of Object.keys(result.fields || {})) {
                if (form.elements[name]) setFieldError(form.elements[name], true);
            }
            showError(result.error || "The prediction could not be completed.");
            return;
        }
        showResult(result);
    } catch (error) {
        showError("The prediction could not be completed. Please check your connection and try again.");
    } finally {
        setLoading(false);
    }
});

// Clear a field's error as soon as the user changes it
form.addEventListener("input", (event) => setFieldError(event.target, false));
form.addEventListener("change", (event) => setFieldError(event.target, false));

document.getElementById("restartButton").addEventListener("click", () => {
    form.reset();
    form.querySelectorAll(".is-invalid").forEach((field) => setFieldError(field, false));
    resultSection.classList.add("d-none");
    form.classList.remove("d-none");
    window.scrollTo({ top: 0, behavior: "smooth" });
});
