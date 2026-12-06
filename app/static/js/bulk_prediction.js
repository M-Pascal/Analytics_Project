// SleepWise Bulk Prediction: uploads a CSV/Excel file to POST /predict/bulk and shows the results
const bulkForm = document.getElementById("bulkForm");
const fileInput = document.getElementById("bulkFile");
const dropZone = document.getElementById("dropZone");
const dropTitle = document.getElementById("dropTitle");
const bulkButton = document.getElementById("bulkButton");
const bulkSpinner = document.getElementById("bulkSpinner");
const bulkButtonText = document.getElementById("bulkButtonText");
const bulkError = document.getElementById("bulkError");
const bulkResults = document.getElementById("bulkResults");
const downloadButton = document.getElementById("downloadButton");

const ALLOWED_EXTENSIONS = [".csv", ".xlsx"];
const MAX_BYTES = 5 * 1024 * 1024;
let selectedFile = null;

function showBulkError(message) {
    bulkError.textContent = message;
    bulkError.classList.remove("d-none");
}

function hideBulkError() {
    bulkError.classList.add("d-none");
}

function checkFile(file) {
    if (!file) return "Please choose a CSV or Excel file first.";
    const name = file.name.toLowerCase();
    const allowed = ALLOWED_EXTENSIONS.some((extension) => name.endsWith(extension));
    if (!allowed) return "Please choose a .csv or .xlsx file.";
    if (file.size > MAX_BYTES) return "The file is larger than 5 MB.";
    return null;
}

function selectFile(file) {
    selectedFile = file;
    hideBulkError();
    dropTitle.textContent = file ? file.name : "Choose a file or drag it here";
    dropZone.classList.toggle("has-file", Boolean(file));
}

function setBulkLoading(isLoading) {
    bulkButton.disabled = isLoading;
    bulkSpinner.classList.toggle("d-none", !isLoading);
    bulkButtonText.textContent = isLoading ? "Predicting..." : "Predict All Rows";
}

// Send the file as multipart form data, the same way an HTML file form does
function uploadFile(format) {
    const formData = new FormData();
    formData.append("file", selectedFile);
    return fetch(`/predict/bulk?format=${format}`, { method: "POST", body: formData });
}

async function readError(response) {
    try {
        const body = await response.json();
        return body.error || "The predictions could not be completed.";
    } catch (error) {
        return "The predictions could not be completed.";
    }
}

function summaryCard(label, value, css) {
    const column = document.createElement("div");
    column.className = "col-6 col-md";
    column.innerHTML = `<div class="summary-card ${css}"><p class="summary-value"></p><p class="summary-label"></p></div>`;
    column.querySelector(".summary-value").textContent = value;
    column.querySelector(".summary-label").textContent = label;
    return column;
}

function showSummary(summary) {
    const cards = document.getElementById("summaryCards");
    cards.innerHTML = "";
    cards.appendChild(summaryCard("Rows in file", summary.total_rows, ""));
    cards.appendChild(summaryCard("Predicted", summary.predicted, "summary-ok"));
    cards.appendChild(summaryCard("Invalid rows", summary.invalid, summary.invalid > 0 ? "summary-bad" : ""));
    for (const [label, count] of Object.entries(summary.class_counts)) {
        cards.appendChild(summaryCard(label, count, "summary-class"));
    }
}

function addCell(row, text, css) {
    const cell = document.createElement("td");
    cell.textContent = text;
    if (css) cell.className = css;
    row.appendChild(cell);
    return cell;
}

function showRows(results) {
    const body = document.getElementById("resultsBody");
    body.innerHTML = "";
    for (const result of results) {
        const row = document.createElement("tr");
        addCell(row, result.row);
        if (result.status === "predicted") {
            const probability = result.probabilities[result.prediction];
            addCell(row, result.prediction, "fw-semibold");
            addCell(row, `${(probability * 100).toFixed(1)}%`);
            addCell(row, result.warnings.join(" ") || "", "small text-warning-emphasis");
        } else {
            row.classList.add("table-danger");
            addCell(row, "Not predicted", "fw-semibold text-danger");
            addCell(row, "-");
            addCell(row, Object.values(result.errors).join(" "), "small");
        }
        body.appendChild(row);
    }
}

function showBulkResults(data) {
    document.getElementById("bulkFileName").textContent = selectedFile.name;
    showSummary(data.summary);
    showRows(data.results);
    bulkForm.classList.add("d-none");
    bulkResults.classList.remove("d-none");
    bulkResults.scrollIntoView({ behavior: "smooth", block: "start" });
}

fileInput.addEventListener("change", () => selectFile(fileInput.files[0] || null));

// Drag and drop onto the upload area
["dragenter", "dragover"].forEach((name) => dropZone.addEventListener(name, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
}));
["dragleave", "drop"].forEach((name) => dropZone.addEventListener(name, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
}));
dropZone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0] || null));

bulkForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    hideBulkError();

    // Ignore extra clicks while a request is already running
    if (bulkButton.disabled) return;

    const problem = checkFile(selectedFile);
    if (problem) {
        showBulkError(problem);
        return;
    }

    setBulkLoading(true);
    try {
        const response = await uploadFile("json");
        if (!response.ok) {
            showBulkError(await readError(response));
            return;
        }
        showBulkResults(await response.json());
    } catch (error) {
        showBulkError("The server could not be reached. Please check that SleepWise is running and try again.");
    } finally {
        setBulkLoading(false);
    }
});

downloadButton.addEventListener("click", async () => {
    const spinner = document.getElementById("downloadSpinner");
    const icon = document.getElementById("downloadIcon");
    downloadButton.disabled = true;
    spinner.classList.remove("d-none");
    icon.classList.add("d-none");
    try {
        const response = await uploadFile("csv");
        if (!response.ok) {
            alert(await readError(response));
            return;
        }
        // Save the CSV returned by the server as a file
        const url = URL.createObjectURL(await response.blob());
        const link = document.createElement("a");
        link.href = url;
        link.download = "sleepwise_predictions.csv";
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
    } catch (error) {
        alert("The download could not be completed. Please try again.");
    } finally {
        downloadButton.disabled = false;
        spinner.classList.add("d-none");
        icon.classList.remove("d-none");
    }
});

document.getElementById("newUploadButton").addEventListener("click", () => {
    bulkForm.reset();
    selectFile(null);
    bulkResults.classList.add("d-none");
    bulkForm.classList.remove("d-none");
    window.scrollTo({ top: 0, behavior: "smooth" });
});
