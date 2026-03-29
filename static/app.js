const form = document.getElementById("uploadForm");
const statusEl = document.getElementById("status");
const resultsPanel = document.getElementById("resultsPanel");
const detectedLanguage = document.getElementById("detectedLanguage");
const targetLanguage = document.getElementById("targetLanguage");
const originalText = document.getElementById("originalText");
const translatedTitle = document.getElementById("translatedTitle");
const translatedText = document.getElementById("translatedText");
const menuRows = document.getElementById("menuRows");
const itemsContainer = document.getElementById("itemsContainer");
const menuPreview = document.getElementById("menuPreview");
const resultsLanguageSwitch = document.getElementById("resultsLanguageSwitch");
const submitBtn = document.getElementById("submitBtn");

let latestResult = null;

const languageNames = {
  en: "English",
  hi: "Hindi",
  kn: "Kannada",
  fr: "French",
  es: "Spanish",
  de: "German",
  it: "Italian",
  pt: "Portuguese",
  ar: "Arabic",
  ja: "Japanese",
  ko: "Korean",
  "zh-CN": "Chinese (Simplified)",
};

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderItems(items) {
  if (!items || items.length === 0) {
    itemsContainer.innerHTML = "<p>No menu items detected.</p>";
    return;
  }

  itemsContainer.innerHTML = items
    .map((item) => {
      const popularBadge = item.popular
        ? '<span class="badge popular">Popular</span>'
        : "";

      return `
        <article class="item-card">
          <h3>${escapeHtml(item.translated || "Unknown Item")}</h3>
          <p><strong>Original:</strong> ${escapeHtml(item.original || "-")}</p>
          <p>${escapeHtml(item.description || "No description available.")}</p>
          <div class="meta">
            <span class="badge">${escapeHtml(item.veg || "Unknown")}</span>
            <span class="badge">${escapeHtml(item.spice || "Medium")}</span>
            ${popularBadge}
          </div>
        </article>
      `;
    })
    .join("");
}

function renderMenuRows(items) {
  if (!items || items.length === 0) {
    menuRows.innerHTML = "<p>No menu rows detected.</p>";
    return;
  }

  menuRows.innerHTML = items
    .map((item) => {
      const translated = escapeHtml(item.translated || "Unknown item");
      const original = escapeHtml(item.original || "-");
      const veg = escapeHtml(item.veg || "Unknown");
      const spice = escapeHtml(item.spice || "Medium");
      return `
        <article class="menu-row">
          <div class="menu-left">
            <h3>${translated}</h3>
            <p><strong>Original:</strong> ${original}</p>
          </div>
          <div class="menu-right">
            <span class="badge">${veg}</span>
            <span class="badge">${spice}</span>
          </div>
        </article>
      `;
    })
    .join("");
}

function populateResultsLanguageSwitch(supportedLanguages, selectedCode) {
  const entries = Object.entries(supportedLanguages || languageNames);
  resultsLanguageSwitch.innerHTML = entries
    .map(([code, name]) => {
      const selectedAttr = code === selectedCode ? "selected" : "";
      return `<option value="${escapeHtml(code)}" ${selectedAttr}>${escapeHtml(name)}</option>`;
    })
    .join("");
}

function renderLanguageFromCache(languageCode) {
  if (!latestResult) {
    return;
  }

  const supported = latestResult.supported_languages || languageNames;
  const chosenCode = languageCode || latestResult.target_language || "en";
  const chosenName = supported[chosenCode] || languageNames[chosenCode] || chosenCode;

  translatedTitle.textContent = `Translated Text (${chosenName})`;
  translatedText.textContent =
    (latestResult.translations_by_language || {})[chosenCode] || latestResult.translated_text || "";

  const localizedItems = (latestResult.items_by_language || {})[chosenCode] || latestResult.items || [];
  renderMenuRows(localizedItems);
  renderItems(localizedItems);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const fileInput = document.getElementById("menuImage");
  if (!fileInput.files.length) {
    statusEl.textContent = "Please choose an image first.";
    return;
  }

  const formData = new FormData();
  formData.append("menu_image", fileInput.files[0]);
  formData.append("target_language", targetLanguage.value);

  const uploadedImageUrl = URL.createObjectURL(fileInput.files[0]);

  submitBtn.disabled = true;
  statusEl.textContent = "Processing image (OCR + translation + AI)...";

  try {
    const response = await fetch("/api/process", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Something went wrong.");
    }

    const selectedCode = data.target_language || targetLanguage.value || "en";

    detectedLanguage.textContent = data.language || "unknown";
    originalText.textContent = data.original_text || "";
    latestResult = data;

    populateResultsLanguageSwitch(data.supported_languages, selectedCode);
    renderLanguageFromCache(selectedCode);
    
    menuPreview.src = uploadedImageUrl;

    resultsPanel.classList.remove("hidden");
    statusEl.textContent = "Done. Scroll down to review translated dishes.";
  } catch (error) {
    statusEl.textContent = `Error: ${error.message}`;
  } finally {
    submitBtn.disabled = false;
  }
});

// Camera tab functionality
const uploadTabBtn = document.getElementById("uploadTabBtn");
const cameraTabBtn = document.getElementById("cameraTabBtn");
const uploadTab = document.getElementById("uploadTab");
const cameraTab = document.getElementById("cameraTab");
const liveCamera = document.getElementById("liveCamera");
const overlayCanvas = document.getElementById("overlayCanvas");
const canvasCtx = overlayCanvas.getContext("2d");
const startCameraBtn = document.getElementById("startCameraBtn");
const stopCameraBtn = document.getElementById("stopCameraBtn");
const capturePhotoBtn = document.getElementById("capturePhotoBtn");
const hoverTooltip = document.getElementById("hoverTooltip");
const tooltipText = document.getElementById("tooltipText");
const tooltipTags = document.getElementById("tooltipTags");
const cameraLanguage = document.getElementById("cameraLanguage");

let cameraStream = null;
let boundingBoxes = [];
let currentBoundingBox = null;

// Tab switching
uploadTabBtn.addEventListener("click", () => {
  uploadTab.classList.remove("hidden");
  cameraTab.classList.add("hidden");
  uploadTabBtn.classList.add("active");
  cameraTabBtn.classList.remove("active");
  stopCamera();
});

cameraTabBtn.addEventListener("click", () => {
  cameraTab.classList.remove("hidden");
  uploadTab.classList.add("hidden");
  cameraTabBtn.classList.add("active");
  uploadTabBtn.classList.remove("active");
});

// Camera control functions
async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    liveCamera.srcObject = cameraStream;
    liveCamera.onloadedmetadata = () => {
      liveCamera.play();
      overlayCanvas.width = liveCamera.offsetWidth;
      overlayCanvas.height = liveCamera.offsetHeight;
      startCameraBtn.classList.add("hidden");
      stopCameraBtn.classList.remove("hidden");
      capturePhotoBtn.classList.remove("hidden");
      statusEl.textContent = "Camera started. Hover over text to translate.";
      drawBoundingBoxesLoop();
    };
  } catch (error) {
    statusEl.textContent = `Camera error: ${error.message}`;
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }
  startCameraBtn.classList.remove("hidden");
  stopCameraBtn.classList.add("hidden");
  capturePhotoBtn.classList.add("hidden");
  hoverTooltip.classList.add("hidden");
  statusEl.textContent = "Camera stopped.";
}

async function capturePhoto() {
  if (!cameraStream) return;

  const canvas = document.createElement("canvas");
  canvas.width = liveCamera.videoWidth;
  canvas.height = liveCamera.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.scale(-1, 1);
  ctx.drawImage(liveCamera, -canvas.width, 0);

  statusEl.textContent = "Processing captured image...";
  capturePhotoBtn.disabled = true;

  try {
    canvas.toBlob(async (blob) => {
      const formData = new FormData();
      formData.append("menu_image", blob, "capture.jpg");
      formData.append("target_language", cameraLanguage.value);

      const response = await fetch("/api/process", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Something went wrong.");
      }

      boundingBoxes = data.bounding_boxes || [];
      detectedLanguage.textContent = data.language || "unknown";
      originalText.textContent = data.original_text || "";
      latestResult = data;

      const selectedCode = data.target_language || cameraLanguage.value || "en";
      populateResultsLanguageSwitch(data.supported_languages, selectedCode);
      renderLanguageFromCache(selectedCode);
      
      // Create a preview by drawing box outlines on captured frame
      const previewCanvas = document.createElement("canvas");
      previewCanvas.width = canvas.width;
      previewCanvas.height = canvas.height;
      const previewCtx = previewCanvas.getContext("2d");
      previewCtx.drawImage(canvas, 0, 0);
      menuPreview.src = previewCanvas.toDataURL();
      
      resultsPanel.classList.remove("hidden");
      statusEl.textContent = "Image processed. Scroll down to review results.";
    });
  } catch (error) {
    statusEl.textContent = `Error: ${error.message}`;
  } finally {
    capturePhotoBtn.disabled = false;
  }
}

resultsLanguageSwitch.addEventListener("change", () => {
  renderLanguageFromCache(resultsLanguageSwitch.value);
});

// Bounding box drawing and hover detection
function drawBoundingBoxesLoop() {
  if (!cameraStream) return;

  canvasCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

  if (boundingBoxes.length > 0) {
    const videoWidth = liveCamera.offsetWidth;
    const videoHeight = liveCamera.offsetHeight;
    const actualWidth = liveCamera.videoWidth;
    const actualHeight = liveCamera.videoHeight;
    const scaleX = videoWidth / actualWidth;
    const scaleY = videoHeight / actualHeight;

    boundingBoxes.forEach((box) => {
      const x = box.x * scaleX;
      const y = box.y * scaleY;
      const width = box.width * scaleX;
      const height = box.height * scaleY;

      // Draw semi-transparent box
      canvasCtx.fillStyle = "rgba(0, 122, 110, 0.15)";
      canvasCtx.fillRect(x, y, width, height);

      // Draw border
      canvasCtx.strokeStyle = "rgba(0, 122, 110, 0.6)";
      canvasCtx.lineWidth = 2;
      canvasCtx.strokeRect(x, y, width, height);

      // Store scaled coordinates for hover detection
      box.scaledX = x;
      box.scaledY = y;
      box.scaledWidth = width;
      box.scaledHeight = height;
    });
  }

  requestAnimationFrame(drawBoundingBoxesLoop);
}

// Hover detection on canvas
overlayCanvas.addEventListener("mousemove", (e) => {
  if (boundingBoxes.length === 0) {
    hoverTooltip.classList.add("hidden");
    return;
  }

  const rect = overlayCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;

  currentBoundingBox = null;
  for (let box of boundingBoxes) {
    if (
      x >= box.scaledX &&
      x <= box.scaledX + box.scaledWidth &&
      y >= box.scaledY &&
      y <= box.scaledY + box.scaledHeight
    ) {
      currentBoundingBox = box;
      break;
    }
  }

  if (currentBoundingBox) {
    tooltipText.textContent = currentBoundingBox.translated || currentBoundingBox.text;
    
    // Get tags from menu items if available
    const matchingItem = document.querySelector(`[data-text="${currentBoundingBox.text}"]`);
    if (matchingItem) {
      const tags = matchingItem.getAttribute("data-tags");
      tooltipTags.textContent = tags || "";
    } else {
      tooltipTags.textContent = `Confidence: ${(currentBoundingBox.confidence * 100).toFixed(0)}%`;
    }

    hoverTooltip.style.left = `${currentBoundingBox.scaledX + currentBoundingBox.scaledWidth / 2 - 80}px`;
    hoverTooltip.style.top = `${currentBoundingBox.scaledY - 80}px`;
    hoverTooltip.classList.remove("hidden");
  } else {
    hoverTooltip.classList.add("hidden");
  }
});

overlayCanvas.addEventListener("mouseleave", () => {
  hoverTooltip.classList.add("hidden");
});

// Button event listeners
startCameraBtn.addEventListener("click", startCamera);
stopCameraBtn.addEventListener("click", stopCamera);
capturePhotoBtn.addEventListener("click", capturePhoto);
