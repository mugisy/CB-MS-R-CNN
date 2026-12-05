(() => {
  "use strict";

  const classes = ["Crack", "Defective curb", "Spalling", "Weed outgrowth"];
  const colors = ["#ff806f", "#ffc66f", "#7bbcff", "#ce9aff"];
  const maximumImages = 100;
  const maximumFileBytes = 20 * 1024 * 1024;
  const maximumPixels = 40_000_000;
  const resizeWidth = 1333;
  const resizeHeight = 800;
  const padDivisor = 32;
  const mean = [123.675, 116.28, 103.53];
  const standardDeviation = [58.395, 57.12, 57.375];

  const el = (selector) => document.querySelector(selector);
  const modelInput = el("#model-file");
  const deviceSelect = el("#device-select");
  const confidence = el("#confidence");
  const confidenceValue = el("#confidence-value");
  const imageInput = el("#image-files");
  const dropZone = el("#drop-zone");
  const selectedFilesElement = el("#selected-files");
  const runButton = el("#run-button");
  const errorMessage = el("#error-message");
  const modelStatus = el("#model-status");
  const runtimeStatus = el("#runtime-status");
  const deviceHint = el("#device-hint");
  const emptyState = el("#empty-state");
  const progressState = el("#progress-state");
  const progressTitle = el("#progress-title");
  const progressDetail = el("#progress-detail");
  const resultsGrid = el("#results-grid");
  const summary = el("#summary");
  const resultsNote = el("#results-note");
  const csvButton = el("#download-csv");
  const zipButton = el("#download-zip");

  let selectedFiles = [];
  let loadedModelFile = null;
  let session = null;
  let csvBlob = null;
  let zipBlob = null;
  let imageResults = [];

  function setError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = !message;
  }

  function setRuntimeStatus(message, state) {
    runtimeStatus.textContent = message;
    runtimeStatus.classList.toggle("ready", state === "ready");
    runtimeStatus.classList.toggle("error", state === "error");
  }

  function formatBytes(bytes) {
    return bytes < 1024 * 1024
      ? `${Math.max(1, Math.round(bytes / 1024))} KB`
      : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function updateRunButton() {
    runButton.disabled = !session || selectedFiles.length === 0;
  }

  function renderSelectedFiles() {
    selectedFilesElement.replaceChildren();
    selectedFiles.forEach((file, index) => {
      const row = document.createElement("div");
      row.className = "file-row";
      const name = document.createElement("span");
      name.className = "file-name";
      name.textContent = file.name;
      const size = document.createElement("span");
      size.className = "file-size";
      size.textContent = formatBytes(file.size);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "remove-file";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Remove ${file.name}`);
      remove.addEventListener("click", () => {
        selectedFiles.splice(index, 1);
        renderSelectedFiles();
      });
      row.append(name, size, remove);
      selectedFilesElement.append(row);
    });
    updateRunButton();
  }

  function addFiles(fileList) {
    setError("");
    let totalBytes = selectedFiles.reduce((sum, file) => sum + file.size, 0);
    for (const file of fileList) {
      if (!/\.(jpe?g|png)$/i.test(file.name)) {
        setError(`${file.name}: only JPG, JPEG, and PNG images are supported.`);
        continue;
      }
      if (file.size > maximumFileBytes) {
        setError(`${file.name}: each image must be no larger than 20 MB.`);
        continue;
      }
      if (selectedFiles.length >= maximumImages) {
        setError(`A maximum of ${maximumImages} images can be processed per run.`);
        break;
      }
      if (totalBytes + file.size > 120 * 1024 * 1024) {
        setError("The combined image size must not exceed 120 MB.");
        break;
      }
      selectedFiles.push(file);
      totalBytes += file.size;
    }
    renderSelectedFiles();
  }

  function browserHasWebGPU() {
    return Boolean(navigator.gpu);
  }

  function configureRuntime() {
    if (!window.ort || !window.ort.InferenceSession) {
      setRuntimeStatus("ONNX Runtime did not load", "error");
      modelStatus.textContent = "The browser runtime could not load. Check the CDN connection and reload.";
      return;
    }
    window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/";
    window.ort.env.wasm.numThreads = window.crossOriginIsolated
      ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1))
      : 1;
    const gpuOption = deviceSelect.querySelector('option[value="webgpu"]');
    gpuOption.disabled = !browserHasWebGPU();
    gpuOption.textContent = browserHasWebGPU()
      ? "GPU · WebGPU"
      : "GPU · WebGPU unavailable";
    deviceHint.textContent = browserHasWebGPU() ? "WebGPU detected" : "CPU available";
    setRuntimeStatus("Browser runtime ready", "ready");
  }

  async function createSession(file, provider) {
    if (!window.ort) {
      throw new Error("ONNX Runtime Web is unavailable. Check your internet connection and reload.");
    }
    const bytes = new Uint8Array(await file.arrayBuffer());
    const options = {
      executionProviders: provider === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
      graphOptimizationLevel: "all",
    };
    return window.ort.InferenceSession.create(bytes, options);
  }

  async function loadModel() {
    const file = modelInput.files && modelInput.files[0];
    if (!file) {
      setError("Choose the CB-MS R-CNN ONNX model file first.");
      return;
    }
    if (!file.name.toLowerCase().endsWith(".onnx")) {
      setError("The model file must have an .onnx extension.");
      return;
    }
    setError("");
    session = null;
    loadedModelFile = null;
    updateRunButton();
    modelStatus.textContent = `Loading ${file.name} (${formatBytes(file.size)})…`;
    setRuntimeStatus("Loading model…");
    try {
      try {
        session = await createSession(file, deviceSelect.value);
      } catch (gpuError) {
        if (deviceSelect.value !== "webgpu") {
          throw gpuError;
        }
        deviceHint.textContent = "WebGPU failed; retrying on CPU";
        session = await createSession(file, "wasm");
        deviceSelect.value = "wasm";
      }
      loadedModelFile = file;
      modelStatus.textContent = `CB-MS R-CNN model ready · ${session.inputNames.length} input`;
      setRuntimeStatus(deviceSelect.value === "webgpu" ? "CB-MS R-CNN loaded · WebGPU" : "CB-MS R-CNN loaded · CPU", "ready");
    } catch (error) {
      session = null;
      modelStatus.textContent = "Could not load the ONNX model.";
      setRuntimeStatus("Model load failed", "error");
      setError(`Model load failed: ${error.message || error}`);
    }
    updateRunButton();
  }

  function resizeAndNormalize(bitmap) {
    const originalWidth = bitmap.width;
    const originalHeight = bitmap.height;
    if (originalWidth * originalHeight > maximumPixels) {
      throw new Error("Image dimensions exceed the 40-megapixel browser limit.");
    }
    const scale = Math.min(resizeWidth / originalWidth, resizeHeight / originalHeight);
    const resizedWidth = Math.max(1, Math.round(originalWidth * scale));
    const resizedHeight = Math.max(1, Math.round(originalHeight * scale));
    const paddedWidth = Math.ceil(resizedWidth / padDivisor) * padDivisor;
    const paddedHeight = Math.ceil(resizedHeight / padDivisor) * padDivisor;
    const canvas = document.createElement("canvas");
    canvas.width = resizedWidth;
    canvas.height = resizedHeight;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(bitmap, 0, 0, resizedWidth, resizedHeight);
    const rgba = context.getImageData(0, 0, resizedWidth, resizedHeight).data;
    const planeSize = paddedWidth * paddedHeight;
    const tensorData = new Float32Array(planeSize * 3);
    const greenOffset = planeSize;
    const blueOffset = planeSize * 2;
    for (let y = 0; y < resizedHeight; y += 1) {
      for (let x = 0; x < resizedWidth; x += 1) {
        const pixel = (y * resizedWidth + x) * 4;
        const output = y * paddedWidth + x;
        tensorData[output] = (rgba[pixel] - mean[0]) / standardDeviation[0];
        tensorData[greenOffset + output] = (rgba[pixel + 1] - mean[1]) / standardDeviation[1];
        tensorData[blueOffset + output] = (rgba[pixel + 2] - mean[2]) / standardDeviation[2];
      }
    }
    return {
      tensor: new window.ort.Tensor("float32", tensorData, [1, 3, paddedHeight, paddedWidth]),
      originalWidth,
      originalHeight,
      resizedWidth,
      resizedHeight,
      scaleX: resizedWidth / originalWidth,
      scaleY: resizedHeight / originalHeight,
    };
  }

  function outputByRole(outputs, names, role, fallbackIndex) {
    const matchingName = names.find((name) => name.toLowerCase().includes(role));
    return matchingName ? outputs[matchingName] : outputs[names[fallbackIndex]];
  }

  function tensorDataForDetection(maskTensor, index, count) {
    if (!maskTensor || !maskTensor.data || !maskTensor.dims || maskTensor.dims.length < 3) {
      return null;
    }
    const dims = maskTensor.dims;
    const height = dims[dims.length - 2];
    const width = dims[dims.length - 1];
    const perMask = height * width;
    const batchSize = dims.length >= 4 ? dims[0] : 1;
    const perBatch = dims.length >= 4 ? dims[1] : count;
    if (batchSize < 1 || index >= perBatch || (index + 1) * perMask > maskTensor.data.length) {
      return null;
    }
    return { data: maskTensor.data, offset: index * perMask, width, height };
  }

  function pasteMask(context, mask, box, color, resizeInfo) {
    if (!mask) return;
    const x1 = Math.max(0, Math.floor(box[0] / resizeInfo.scaleX));
    const y1 = Math.max(0, Math.floor(box[1] / resizeInfo.scaleY));
    const x2 = Math.min(resizeInfo.originalWidth, Math.ceil(box[2] / resizeInfo.scaleX));
    const y2 = Math.min(resizeInfo.originalHeight, Math.ceil(box[3] / resizeInfo.scaleY));
    if (x2 <= x1 || y2 <= y1) return;

    const maskCanvas = document.createElement("canvas");
    maskCanvas.width = mask.width;
    maskCanvas.height = mask.height;
    const maskContext = maskCanvas.getContext("2d");
    const imageData = maskContext.createImageData(mask.width, mask.height);
    const rgb = color.match(/\w\w/g).map((part) => parseInt(part, 16));
    for (let pixel = 0; pixel < mask.width * mask.height; pixel += 1) {
      const value = Number(mask.data[mask.offset + pixel]);
      if (value >= 0.5) {
        const at = pixel * 4;
        imageData.data[at] = rgb[0];
        imageData.data[at + 1] = rgb[1];
        imageData.data[at + 2] = rgb[2];
        imageData.data[at + 3] = 100;
      }
    }
    maskContext.putImageData(imageData, 0, 0);
    context.drawImage(maskCanvas, x1, y1, x2 - x1, y2 - y1);
  }

  function drawDetections(file, bitmap, resizeInfo, dets, labels, masks) {
    const canvas = document.createElement("canvas");
    canvas.width = resizeInfo.originalWidth;
    canvas.height = resizeInfo.originalHeight;
    const context = canvas.getContext("2d");
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const detectionCount = dets.dims[1] || 0;
    const columns = dets.dims[dets.dims.length - 1] || 5;
    const threshold = Number(confidence.value);
    const accepted = [];

    for (let index = 0; index < detectionCount; index += 1) {
      const at = index * columns;
      const score = Number(dets.data[at + 4]);
      const label = Number(labels.data[index]);
      if (!Number.isFinite(score) || score < threshold || label < 0 || label >= classes.length) {
        continue;
      }
      const box = [
        Number(dets.data[at]),
        Number(dets.data[at + 1]),
        Number(dets.data[at + 2]),
        Number(dets.data[at + 3]),
      ];
      if (!box.every(Number.isFinite)) continue;
      accepted.push({ index, score, label, box });
    }

    for (const item of accepted) {
      const color = colors[item.label];
      const mask = tensorDataForDetection(masks, item.index, detectionCount);
      pasteMask(context, mask, item.box, color, resizeInfo);
      const x1 = Math.max(0, item.box[0] / resizeInfo.scaleX);
      const y1 = Math.max(0, item.box[1] / resizeInfo.scaleY);
      const x2 = Math.min(canvas.width, item.box[2] / resizeInfo.scaleX);
      const y2 = Math.min(canvas.height, item.box[3] / resizeInfo.scaleY);
      context.lineWidth = Math.max(2, canvas.width / 500);
      context.strokeStyle = color;
      context.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const title = `${classes[item.label]} ${(item.score * 100).toFixed(1)}%`;
      context.font = `600 ${Math.max(14, canvas.width / 70)}px Segoe UI, sans-serif`;
      const textWidth = context.measureText(title).width;
      const labelY = Math.max(0, y1 - 25);
      context.fillStyle = color;
      context.fillRect(x1, labelY, textWidth + 12, 24);
      context.fillStyle = "#101a22";
      context.fillText(title, x1 + 6, labelY + 17);
    }

    return new Promise((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (!blob) {
          reject(new Error(`Could not create an annotated image for ${file.name}.`));
          return;
        }
        resolve({ file, blob, count: accepted.length });
      }, "image/png");
    });
  }

  function csvEscape(value) {
    const text = String(value ?? "");
    return `"${text.replaceAll('"', '""')}"`;
  }

  function buildCsv(results) {
    const rows = [["image", "model", "class", "confidence", "x1", "y1", "x2", "y2", "image_detection_count"]];
    for (const result of results) {
      if (result.detections.length === 0) {
        rows.push([result.file.name, "CB-MS R-CNN", "", "", "", "", "", "", 0]);
      } else {
        for (const detection of result.detections) {
          rows.push([
            result.file.name,
            "CB-MS R-CNN",
            classes[detection.label],
            detection.score.toFixed(6),
            ...detection.box.map((value) => value.toFixed(2)),
            result.detections.length,
          ]);
        }
      }
    }
    return new Blob([rows.map((row) => row.map(csvEscape).join(",")).join("\r\n")], {
      type: "text/csv;charset=utf-8",
    });
  }

  function addResultCard(result, index) {
    const card = document.createElement("article");
    card.className = "result-card";
    const imageWrap = document.createElement("div");
    imageWrap.className = "result-image-wrap";
    const image = document.createElement("img");
    image.className = "result-image";
    image.alt = `CB-MS R-CNN detection result for ${result.file.name}`;
    image.src = URL.createObjectURL(result.blob);
    image.addEventListener("load", () => URL.revokeObjectURL(image.src), { once: true });
    imageWrap.append(image);
    const caption = document.createElement("div");
    caption.className = "result-caption";
    const name = document.createElement("strong");
    name.textContent = result.file.name;
    const count = document.createElement("span");
    count.className = "detection-count";
    count.textContent = `${result.count} found`;
    const download = document.createElement("a");
    download.className = "image-download";
    download.href = URL.createObjectURL(result.blob);
    download.download = `cb_ms_rcnn_detected_${String(index + 1).padStart(3, "0")}.png`;
    download.textContent = "Download annotated image";
    download.addEventListener("click", () => {
      setTimeout(() => URL.revokeObjectURL(download.href), 60_000);
    }, { once: true });
    caption.append(name, count);
    card.append(imageWrap, caption, download);
    resultsGrid.append(card);
  }

  async function runDetection() {
    setError("");
    if (!session || !loadedModelFile) {
      setError("Load the CB-MS R-CNN ONNX model before running detection.");
      return;
    }
    if (selectedFiles.length === 0) {
      setError("Add at least one JPG, JPEG, or PNG image.");
      return;
    }

    runButton.disabled = true;
    runButton.firstElementChild.textContent = "Running inference…";
    emptyState.hidden = true;
    progressState.hidden = false;
    resultsGrid.replaceChildren();
    summary.hidden = true;
    csvButton.hidden = true;
    zipButton.hidden = true;
    resultsNote.textContent = "Processing images locally in this browser.";
    imageResults = [];
    try {
      for (let index = 0; index < selectedFiles.length; index += 1) {
        const file = selectedFiles[index];
        progressTitle.textContent = `Analyzing image ${index + 1} of ${selectedFiles.length}`;
        progressDetail.textContent = file.name;
        const bitmap = await createImageBitmap(file);
        try {
          const input = resizeAndNormalize(bitmap);
          const outputs = await session.run({
            [session.inputNames[0]]: input.tensor,
          });
          const names = session.outputNames;
          const dets = outputByRole(outputs, names, "dets", 0);
          const labels = outputByRole(outputs, names, "labels", 1);
          const masks = outputByRole(outputs, names, "masks", 2);
          if (!dets || !labels || !dets.dims || dets.dims.length < 2) {
            throw new Error("The selected ONNX file does not expose the expected detection outputs.");
          }
          const annotated = await drawDetections(file, bitmap, input, dets, labels, masks);
          const detections = [];
          const numDetections = dets.dims[1] || 0;
          const columns = dets.dims[dets.dims.length - 1] || 5;
          for (let detectionIndex = 0; detectionIndex < numDetections; detectionIndex += 1) {
            const at = detectionIndex * columns;
            const score = Number(dets.data[at + 4]);
            const label = Number(labels.data[detectionIndex]);
            if (Number.isFinite(score) && score >= Number(confidence.value) && label >= 0 && label < classes.length) {
              detections.push({
                label,
                score,
                box: [
                  Number(dets.data[at]) / input.scaleX,
                  Number(dets.data[at + 1]) / input.scaleY,
                  Number(dets.data[at + 2]) / input.scaleX,
                  Number(dets.data[at + 3]) / input.scaleY,
                ],
              });
            }
          }
          imageResults.push({ ...annotated, detections });
        } finally {
          bitmap.close();
        }
      }

      imageResults.forEach(addResultCard);
      const count = imageResults.reduce((sum, result) => sum + result.count, 0);
      summary.innerHTML = `<span><strong>${imageResults.length}</strong> images</span><span><strong>${count}</strong> detections</span><span><strong>${Number(confidence.value).toFixed(2)}</strong> threshold</span>`;
      summary.hidden = false;
      csvBlob = buildCsv(imageResults);
      csvButton.hidden = false;
      zipButton.hidden = false;
      resultsNote.textContent = "Annotated images are ready to download.";
      setRuntimeStatus(`Inference complete · ${count} detections`, "ready");
    } catch (error) {
      setError(`Inference failed: ${error.message || error}`);
      resultsNote.textContent = "The run did not complete.";
      setRuntimeStatus("Inference failed", "error");
    } finally {
      progressState.hidden = true;
      runButton.firstElementChild.textContent = "Run detection";
      updateRunButton();
    }
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  }

  modelInput.addEventListener("change", () => {
    if (modelInput.files && modelInput.files[0]) loadModel();
  });
  deviceSelect.addEventListener("change", () => {
    if (modelInput.files && modelInput.files[0]) loadModel();
  });
  confidence.addEventListener("input", () => {
    confidenceValue.value = Number(confidence.value).toFixed(2);
  });
  imageInput.addEventListener("change", (event) => {
    addFiles(event.target.files);
    imageInput.value = "";
  });
  runButton.addEventListener("click", runDetection);
  csvButton.addEventListener("click", () => {
    if (csvBlob) downloadBlob(csvBlob, "cb_ms_rcnn_detection_summary.csv");
  });
  zipButton.addEventListener("click", async () => {
    if (!window.JSZip) {
      setError("The ZIP utility did not load. Download images individually instead.");
      return;
    }
    zipButton.disabled = true;
    try {
      const archive = new window.JSZip();
      imageResults.forEach((result, index) => {
        const safeName = result.file.name.replace(/[^\w.-]+/g, "_").replace(/\.(jpe?g|png)$/i, "");
        archive.file(`cb_ms_rcnn_detected_${String(index + 1).padStart(3, "0")}_${safeName}.png`, result.blob);
      });
      archive.file("cb_ms_rcnn_detection_summary.csv", csvBlob);
      zipBlob = await archive.generateAsync({ type: "blob" });
      downloadBlob(zipBlob, "cb_ms_rcnn_detection_results.zip");
    } catch (error) {
      setError(`Could not package the results: ${error.message || error}`);
    } finally {
      zipButton.disabled = false;
    }
  });

  for (const eventName of ["dragenter", "dragover"]) {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.add("drag-over");
    });
  }
  for (const eventName of ["dragleave", "drop"]) {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove("drag-over");
    });
  }
  dropZone.addEventListener("drop", (event) => addFiles(event.dataTransfer.files));

  el("#font-larger").addEventListener("click", () => document.body.classList.add("large-text"));
  el("#font-smaller").addEventListener("click", () => document.body.classList.remove("large-text"));

  configureRuntime();
  updateRunButton();
})();
