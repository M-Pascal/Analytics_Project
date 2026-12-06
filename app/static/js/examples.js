// SleepWise Examples: fills the Self-Check form (from self_check.js) with a real test-set person
const examples = JSON.parse(document.getElementById("exampleData").textContent);
const exampleBanner = document.getElementById("exampleBanner");
const recordedLabel = document.getElementById("recordedLabel");
let loadedExample = null;

function clearFormState() {
    form.reset();
    form.querySelectorAll(".is-invalid").forEach((field) => setFieldError(field, false));
    setGenderError(false);
    formError.classList.add("d-none");
    resultSection.classList.add("d-none");
    form.classList.remove("d-none");
}

function markSelectedCard(index) {
    document.querySelectorAll(".example-card").forEach((card) => card.classList.remove("is-selected"));
    if (index !== null) document.getElementById(`exampleCard${index}`).classList.add("is-selected");
}

function showBanner(example) {
    exampleBanner.innerHTML = `
        <i class="bi bi-check2-circle me-1" aria-hidden="true"></i>
        <strong></strong> loaded. Press <strong>See My Result</strong> to get the
        prediction, or change any value first.`;
    exampleBanner.querySelector("strong").textContent = `Person ${example.person_id}`;
    exampleBanner.classList.remove("d-none");
}

function fillExample(index) {
    const example = examples[index];
    clearFormState();

    for (const [name, value] of Object.entries(example.answers)) {
        if (name === "gender") {
            form.querySelector(`input[name="gender"][value="${value}"]`).checked = true;
        } else {
            form.elements[name].value = value;
        }
    }

    loadedExample = example;
    recordedLabel.textContent = `Recorded in the dataset: ${example.recorded}`;
    recordedLabel.classList.remove("d-none");
    markSelectedCard(index);
    showBanner(example);
    exampleBanner.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Once a value is changed by hand, the recorded label no longer describes the answers
function forgetExample() {
    if (loadedExample === null) return;
    loadedExample = null;
    recordedLabel.classList.add("d-none");
    markSelectedCard(null);
    exampleBanner.textContent = "You changed the example, so the result will not show its recorded label.";
}

document.querySelectorAll(".example-button").forEach((button) => {
    button.addEventListener("click", () => fillExample(Number(button.dataset.exampleIndex)));
});

form.addEventListener("input", forgetExample);
form.addEventListener("change", forgetExample);

document.getElementById("restartButton").addEventListener("click", () => {
    loadedExample = null;
    recordedLabel.classList.add("d-none");
    exampleBanner.classList.add("d-none");
    markSelectedCard(null);
});
