const modelSelect = document.querySelector('#model-select');
const deviceSelect = document.querySelector('#device-select');
const confidence = document.querySelector('#confidence');
const confidenceValue = document.querySelector('#confidence-value');
const imageInput = document.querySelector('#image-input');
const dropZone = document.querySelector('#drop-zone');
const fileList = document.querySelector('#file-list');
const runButton = document.querySelector('#run-button');
const errorMessage = document.querySelector('#error-message');
const modelHint = document.querySelector('#model-hint');
const deviceBadge = document.querySelector('#device-badge');
const runtimeLabel = document.querySelector('#runtime-label');
const emptyState = document.querySelector('#empty-state');
const loadingState = document.querySelector('#loading-state');
const resultsGrid = document.querySelector('#results-grid');
const resultsSummary = document.querySelector('#results-summary');
const resultsSubtitle = document.querySelector('#results-subtitle');
const csvLink = document.querySelector('#csv-link');
const imagesZipLink = document.querySelector('#images-zip-link');
const runDetails = document.querySelector('#run-details');

let selectedFiles = [];
let modelsLoaded = false;
let devicesLoaded = false;

function formatBytes(bytes) {
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function clearError() {
  errorMessage.textContent = '';
  errorMessage.hidden = true;
}

function updateRunButton() {
  const modelIsReady = modelSelect.value
    && modelSelect.selectedOptions[0]
    && modelSelect.selectedOptions[0].dataset.available === 'true';
  runButton.disabled = !modelsLoaded || !devicesLoaded || !modelIsReady || selectedFiles.length === 0;
}

function renderFiles() {
  fileList.replaceChildren();
  selectedFiles.forEach((file, index) => {
    const row = document.createElement('div');
    row.className = 'file-entry';
    const name = document.createElement('span');
    name.className = 'file-entry-name';
    name.textContent = file.name;
    const size = document.createElement('span');
    size.className = 'file-entry-size';
    size.textContent = formatBytes(file.size);
    const remove = document.createElement('button');
    remove.className = 'remove-file';
    remove.type = 'button';
    remove.textContent = '×';
    remove.setAttribute('aria-label', `Remove ${file.name}`);
    remove.addEventListener('click', () => {
      selectedFiles.splice(index, 1);
      renderFiles();
    });
    row.append(name, size, remove);
    fileList.append(row);
  });
  updateRunButton();
}

function addFiles(fileCollection) {
  clearError();
  const incoming = Array.from(fileCollection);
  const valid = incoming.filter((file) => /\.(jpe?g|png)$/i.test(file.name));
  if (valid.length !== incoming.length) {
    showError('Only JPG, JPEG, and PNG images are supported.');
  }
  const oversized = valid.filter((file) => file.size > 20 * 1024 * 1024);
  if (oversized.length) {
    showError('Each image must be smaller than 20 MB.');
  }
  const accepted = valid.filter((file) => file.size <= 20 * 1024 * 1024);
  const additions = [];
  let totalBytes = selectedFiles.reduce((sum, file) => sum + file.size, 0);
  for (const file of accepted) {
    if (selectedFiles.length + additions.length >= 100) {
      showError('A maximum of 100 images can be processed per request.');
      break;
    }
    if (totalBytes + file.size > 120 * 1024 * 1024) {
      showError('The combined image size must be no more than 120 MB.');
      break;
    }
    additions.push(file);
    totalBytes += file.size;
  }
  selectedFiles = [...selectedFiles, ...additions];
  renderFiles();
}

async function loadModels() {
  try {
    const response = await fetch('/api/models');
    const data = await response.json();
    modelSelect.replaceChildren();
    for (const model of data.models) {
      const option = document.createElement('option');
      option.value = model.id;
      option.textContent = model.available ? model.name : `${model.name} — checkpoint missing`;
      option.disabled = !model.available;
      option.dataset.available = String(model.available);
      modelSelect.append(option);
    }
    const available = data.models.filter((model) => model.available);
    modelSelect.disabled = available.length === 0;
    if (available.length) {
      const preferredModel = available.find((model) => model.id === 'a6-mask-scoring') || available[0];
      modelSelect.value = preferredModel.id;
      modelHint.textContent = `${available.length} model${available.length === 1 ? '' : 's'} ready.`;
      runtimeLabel.textContent = 'Models ready';
    } else {
      modelSelect.disabled = true;
      modelHint.textContent = 'No checkpoints found. Add the configured .pth files under checkpoints/ and restart the app.';
      runtimeLabel.textContent = 'Waiting for checkpoints';
    }
    modelsLoaded = true;
  } catch (_error) {
    modelHint.textContent = 'Could not load the model catalog. Check the application log.';
    runtimeLabel.textContent = 'Catalog unavailable';
    showError('The model catalog could not be loaded.');
  }
  updateRunButton();
}

async function loadDevices() {
  try {
    const response = await fetch('/api/devices');
    const data = await response.json();
    deviceSelect.replaceChildren();
    for (const device of data.devices) {
      const option = document.createElement('option');
      option.value = device.id;
      option.textContent = device.name;
      deviceSelect.append(option);
    }
    deviceSelect.value = data.devices.some((device) => device.id === 'cuda:0') ? 'cuda:0' : 'cpu';
    deviceSelect.disabled = false;
    deviceBadge.querySelector('span:last-child').textContent =
      deviceSelect.value === 'cpu' ? 'CPU ready' : 'GPU ready';
    devicesLoaded = true;
  } catch (_error) {
    deviceSelect.replaceChildren(new Option('Device detection failed', ''));
    showError('Could not detect the inference device. Check that PyTorch is installed.');
  }
  updateRunButton();
}

function addResultCard(item, index) {
  const card = document.createElement('article');
  card.className = 'result-card';
  const imageWrap = document.createElement('div');
  imageWrap.className = 'result-image-wrap';
  const image = document.createElement('img');
  image.className = 'result-image';
  image.src = item.image_url;
  image.alt = `Detection overlay for ${item.name}`;
  image.loading = 'lazy';
  imageWrap.append(image);
  const caption = document.createElement('div');
  caption.className = 'result-caption';
  const name = document.createElement('strong');
  name.textContent = item.name;
  const count = document.createElement('span');
  count.className = 'detection-count';
  count.textContent = `${item.detection_count} found`;
  const download = document.createElement('a');
  download.className = 'result-download-link';
  download.href = item.download_url;
  download.download = `detected_${String(index + 1).padStart(3, '0')}.jpg`;
  download.textContent = 'Download';
  caption.append(name, count, download);
  card.append(imageWrap, caption);
  resultsGrid.append(card);
}

async function runDetection() {
  clearError();
  if (!selectedFiles.length) {
    showError('Choose at least one image first.');
    return;
  }
  if (!modelSelect.value || modelSelect.selectedOptions[0].dataset.available !== 'true') {
    showError('Choose a model with an installed checkpoint.');
    return;
  }

  const formData = new FormData();
  formData.append('model', modelSelect.value);
  formData.append('device', deviceSelect.value);
  formData.append('confidence', confidence.value);
  selectedFiles.forEach((file) => formData.append('images', file));

  runButton.disabled = true;
  runButton.querySelector('span:nth-child(2)').textContent = 'Running inference…';
  emptyState.hidden = true;
  resultsGrid.replaceChildren();
  resultsSummary.hidden = true;
  runDetails.hidden = true;
  csvLink.hidden = true;
  imagesZipLink.hidden = true;
  loadingState.hidden = false;
  resultsSubtitle.textContent = 'Processing uploaded images with the selected checkpoint.';

  try {
    const response = await fetch('/api/detect', { method: 'POST', body: formData });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || 'Detection failed. Check the application log.');
    }
    result.images.forEach(addResultCard);
    resultsSummary.replaceChildren();
    const chips = [
      ['Images', result.images.length],
      ['Detections', result.detection_count],
      ['Confidence', Number(result.confidence).toFixed(2)],
    ];
    for (const [label, value] of chips) {
      const chip = document.createElement('span');
      chip.className = 'summary-chip';
      chip.innerHTML = `<strong>${value}</strong> ${label}`;
      resultsSummary.append(chip);
    }
    resultsSummary.hidden = false;
    csvLink.href = result.csv_url;
    imagesZipLink.href = result.images_zip_url;
    csvLink.hidden = false;
    imagesZipLink.hidden = false;
    runDetails.replaceChildren();
    const modelDetail = document.createElement('span');
    modelDetail.innerHTML = `Model: <strong></strong>`;
    modelDetail.querySelector('strong').textContent = result.model;
    const deviceDetail = document.createElement('span');
    deviceDetail.innerHTML = `Device: <strong></strong>`;
    deviceDetail.querySelector('strong').textContent =
      result.device === 'cpu' ? 'CPU' : result.device;
    runDetails.append(modelDetail, deviceDetail);
    runDetails.hidden = false;
    resultsSubtitle.textContent = 'Annotated images are ready. Download the CSV for detection details.';
    runtimeLabel.textContent = 'Inference complete';
  } catch (error) {
    showError(error.message);
    emptyState.hidden = false;
    resultsSubtitle.textContent = 'The previous run did not complete.';
  } finally {
    loadingState.hidden = true;
    runButton.querySelector('span:nth-child(2)').textContent = 'Run detection';
    updateRunButton();
  }
}

confidence.addEventListener('input', () => {
  confidenceValue.value = Number(confidence.value).toFixed(2);
});
imageInput.addEventListener('change', (event) => {
  addFiles(event.target.files);
  imageInput.value = '';
});
modelSelect.addEventListener('change', updateRunButton);
deviceSelect.addEventListener('change', () => {
  deviceBadge.querySelector('span:last-child').textContent =
    deviceSelect.value === 'cpu' ? 'CPU ready' : 'GPU selected';
});
runButton.addEventListener('click', runDetection);

for (const eventName of ['dragenter', 'dragover']) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add('drag-over');
  });
}
for (const eventName of ['dragleave', 'drop']) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove('drag-over');
  });
}
dropZone.addEventListener('drop', (event) => addFiles(event.dataTransfer.files));

loadModels();
loadDevices();
