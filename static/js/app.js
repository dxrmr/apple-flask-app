const imageInput = document.getElementById("image-input");
const previewWrap = document.getElementById("preview-wrap");
const imagePreview = document.getElementById("image-preview");
const previewFrame = document.querySelector(".preview-frame");
const focusMarker = document.getElementById("focus-marker");
const focusX = document.getElementById("focus-x");
const focusY = document.getElementById("focus-y");
const clearFocus = document.getElementById("clear-focus");
const dropZone = document.querySelector(".drop-zone");

function clearLocalPoint() {
    focusX.value = "";
    focusY.value = "";
    focusMarker.classList.add("hidden");
}

if (imageInput) {
    imageInput.addEventListener("change", () => {
        const file = imageInput.files && imageInput.files[0];
        clearLocalPoint();

        if (!file) {
            previewWrap.classList.add("hidden");
            imagePreview.removeAttribute("src");
            return;
        }

        imagePreview.src = URL.createObjectURL(file);
        previewWrap.classList.remove("hidden");
    });
}

if (previewFrame) {
    previewFrame.addEventListener("click", (event) => {
        if (!imagePreview.src) return;

        const rect = imagePreview.getBoundingClientRect();
        const x = (event.clientX - rect.left) / rect.width;
        const y = (event.clientY - rect.top) / rect.height;

        if (x < 0 || x > 1 || y < 0 || y > 1) return;

        focusX.value = x.toFixed(5);
        focusY.value = y.toFixed(5);
        focusMarker.style.left = `${x * 100}%`;
        focusMarker.style.top = `${y * 100}%`;
        focusMarker.classList.remove("hidden");
    });
}

if (clearFocus) {
    clearFocus.addEventListener("click", clearLocalPoint);
}

if (dropZone) {
    ["dragenter", "dragover"].forEach((eventName) => {
        dropZone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropZone.classList.add("is-dragover");
        });
    });

    ["dragleave", "drop"].forEach((eventName) => {
        dropZone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropZone.classList.remove("is-dragover");
        });
    });

    dropZone.addEventListener("drop", (event) => {
        const file = event.dataTransfer.files && event.dataTransfer.files[0];
        if (!file || !imageInput) return;

        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        imageInput.files = dataTransfer.files;
        imageInput.dispatchEvent(new Event("change"));
    });
}
