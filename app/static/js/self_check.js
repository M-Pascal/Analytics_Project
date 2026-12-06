// SleepWise Self-Check: validates the form, calls POST /predict and shows the result
const form = document.getElementById("selfCheckForm");
const submitButton = document.getElementById("submitButton");
const submitSpinner = document.getElementById("submitSpinner");
const submitText = document.getElementById("submitText");
const formError = document.getElementById("formError");
const resultSection = document.getElementById("resultSection");

const NUMBER_FIELDS = [
    "age",
    "sleep_duration",
    "physical_activity_level",
    "daily_steps",
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
];
const SELECT_FIELDS = ["occupation", "quality_of_sleep", "stress_level", "bmi_category"];
const WHOLE_NUMBER_FIELDS = ["quality_of_sleep", "stress_level"];

// Icon and colour for each predicted class
const CLASS_STYLES = {
    "No Sleep Disorder": { icon: "bi-check-circle", css: "result-none" },
    "Insomnia": { icon: "bi-moon-stars", css: "result-insomnia" },
    "Sleep Apnea": { icon: "bi-lungs", css: "result-apnea" },
};

function setFieldError(field, hasError, message) {
    field.classList.toggle("is-invalid", hasError);
    const feedback = document.getElementById(`${field.id}Error`);
    if (!feedback) return;
    // Remember the default message so a custom one can be undone later
    if (!feedback.dataset.defaultText) feedback.dataset.defaultText = feedback.textContent;
    feedback.textContent = message || feedback.dataset.defaultText;
}

function setGenderError(hasError) {
    document.getElementById("genderError").classList.toggle("d-block", hasError);
}

function isValidNumber(field) {
    const text = field.value.trim();
    const value = Number(text);
    const step = Number(field.step);
    if (text === "" || !Number.isFinite(value)) return false;
    if (value < Number(field.min) || value > Number(field.max)) return false;
    // Whole-number questions must not have decimals
    return step !== 1 || Number.isInteger(value);
}

function validateForm() {
    let isValid = true;

    for (const name of NUMBER_FIELDS) {
        const field = form.elements[name];
        const badValue = !isValidNumber(field);
        setFieldError(field, badValue);
        if (badValue) isValid = false;
    }

    for (const name of SELECT_FIELDS) {
        const field = form.elements[name];
        const badValue = field.value === "";
        setFieldError(field, badValue);
        if (badValue) isValid = false;
    }

    const genderMissing = form.elements.gender.value === "";
    setGenderError(genderMissing);
    if (genderMissing) isValid = false;

    // Systolic (top number) must be higher than diastolic (bottom number)
    const systolic = form.elements.systolic_bp;
    const diastolic = form.elements.diastolic_bp;
    if (isValidNumber(systolic) && isValidNumber(diastolic)
        && Number(systolic.value) <= Number(diastolic.value)) {
        setFieldError(systolic, true, "Systolic (top number) must be higher than diastolic (bottom number).");
        isValid = false;
    }

    return isValid;
}

function collectAnswers() {
    const answers = {
        gender: form.elements.gender.value,
        occupation: form.elements.occupation.value,
        bmi_category: form.elements.bmi_category.value,
    };
    for (const name of NUMBER_FIELDS.concat(WHOLE_NUMBER_FIELDS)) {
        answers[name] = Number(form.elements[name].value);
    }
    return answers;
}

function setLoading(isLoading) {
    submitButton.disabled = isLoading;
    submitSpinner.classList.toggle("d-none", !isLoading);
    submitText.textContent = isLoading ? "Checking your answers..." : "See My Result";
}

function showError(message) {
    formError.textContent = message;
    formError.classList.remove("d-none");
    formError.scrollIntoView({ behavior: "smooth", block: "center" });
}

function showProbabilities(probabilities, prediction) {
    const list = document.getElementById("probabilityList");
    list.innerHTML = "";

    // Highest probability first
    const entries = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
    for (const [label, probability] of entries) {
        const percent = (probability * 100).toFixed(1);
        const row = document.createElement("div");
        row.className = "probability-row" + (label === prediction ? " is-predicted" : "");
        row.innerHTML = `
            <div class="d-flex justify-content-between">
                <span class="probability-label"></span>
                <strong>${percent}%</strong>
            </div>
            <div class="progress probability-bar" role="progressbar"
                 aria-valuemin="0" aria-valuemax="100" aria-valuenow="${percent}">
                <div class="progress-bar" style="width: ${percent}%"></div>
            </div>`;
        row.querySelector(".probability-label").textContent = label;
        row.querySelector(".probability-bar").setAttribute("aria-label", `${label} probability`);
        list.appendChild(row);
    }
}

function showWarnings(warnings) {
    const box = document.getElementById("resultWarnings");
    box.innerHTML = "";
    box.classList.toggle("d-none", warnings.length === 0);
    if (warnings.length === 0) return;

    const title = document.createElement("strong");
    title.textContent = "Some answers are outside the range of the training data:";
    const list = document.createElement("ul");
    list.className = "mb-0 mt-1";
    for (const warning of warnings) {
        const item = document.createElement("li");
        item.textContent = warning;
        list.appendChild(item);
    }
    box.append(title, list);
}

function showResult(result) {
    const style = CLASS_STYLES[result.prediction] || { icon: "bi-clipboard2-pulse", css: "" };
    const card = resultSection.querySelector(".result-card");
    card.classList.remove("result-none", "result-insomnia", "result-apnea");
    if (style.css) card.classList.add(style.css);

    document.getElementById("resultIcon").innerHTML = `<i class="bi ${style.icon}" aria-hidden="true"></i>`;
    document.getElementById("resultLabel").textContent = result.prediction;
    document.getElementById("resultMessage").textContent = result.message;
    showProbabilities(result.probabilities || {}, result.prediction);
    showWarnings(result.warnings || []);

    form.classList.add("d-none");
    resultSection.classList.remove("d-none");
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    formError.classList.add("d-none");

    // Ignore extra clicks while a request is already running
    if (submitButton.disabled) return;

    if (!validateForm()) {
        showError("Please answer every question with a valid value. Check the highlighted fields.");
        return;
    }

    setLoading(true);
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(collectAnswers()),
        });
        const result = await response.json();

        if (!response.ok) {
            // Highlight the fields the server rejected
            for (const [name, message] of Object.entries(result.fields || {})) {
                if (name === "gender") setGenderError(true);
                else if (form.elements[name]) setFieldError(form.elements[name], true, message);
            }
            showError(result.error || "The prediction could not be completed. Please try again.");
            return;
        }
        showResult(result);
    } catch (error) {
        showError("The server could not be reached. Please check that SleepWise is running and try again.");
    } finally {
        setLoading(false);
    }
});

// Clear a field's error as soon as the user changes it
form.addEventListener("input", (event) => setFieldError(event.target, false));
form.addEventListener("change", (event) => {
    if (event.target.name === "gender") setGenderError(false);
    else setFieldError(event.target, false);
});

document.getElementById("restartButton").addEventListener("click", () => {
    form.reset();
    form.querySelectorAll(".is-invalid").forEach((field) => setFieldError(field, false));
    setGenderError(false);
    resultSection.classList.add("d-none");
    form.classList.remove("d-none");
    window.scrollTo({ top: 0, behavior: "smooth" });
});
