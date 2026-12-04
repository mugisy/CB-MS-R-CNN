"""Local web interface for CB-MS R-CNN instance-segmentation inference."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import shutil
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, render_template, request, send_file, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
RUNS_DIR = APP_DIR / "runs"
MODEL_CATALOG_PATH = APP_DIR / "models.json"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_FILE_BYTES = 120 * 1024 * 1024
MAX_FILES_PER_REQUEST = 100
MAX_IMAGE_PIXELS = 40_000_000
RUN_RETENTION_SECONDS = 24 * 60 * 60

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024
app.logger.setLevel(logging.INFO)

with MODEL_CATALOG_PATH.open(encoding="utf-8") as catalog_file:
    MODEL_CATALOG = json.load(catalog_file)

_INFERENCE_LOCK = threading.Lock()
_INFERENCER: Any = None
_INFERENCER_KEY: tuple[str, str] | None = None


def _repo_path(relative_path: str) -> Path:
    path = (ROOT / relative_path).resolve()
    try:
        path.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError("Model paths must stay inside the repository.") from exc
    return path


def _model_entry(model_id: str) -> dict[str, Any] | None:
    return next(
        (entry for entry in MODEL_CATALOG if entry.get("id") == model_id),
        None,
    )


def _model_status(entry: dict[str, Any]) -> dict[str, Any]:
    config_path = _repo_path(entry["config"])
    checkpoint_path = _repo_path(entry["checkpoint"])
    config_exists = config_path.is_file()
    checkpoint_exists = checkpoint_path.is_file()
    return {
        **entry,
        "available": config_exists and checkpoint_exists,
        "config_exists": config_exists,
        "checkpoint_exists": checkpoint_exists,
    }


def _available_devices() -> list[dict[str, str]]:
    import torch

    devices = [{"id": "cpu", "name": "CPU"}]
    if torch.cuda.is_available():
        devices.append({
            "id": "cuda:0",
            "name": f"GPU — {torch.cuda.get_device_name(0)}",
        })
    return devices


def _get_inferencer(entry: dict[str, Any], device: str) -> Any:
    global _INFERENCER, _INFERENCER_KEY

    key = (entry["id"], device)
    if _INFERENCER is not None and _INFERENCER_KEY == key:
        return _INFERENCER

    _INFERENCER = None
    _INFERENCER_KEY = None
    config_path = _repo_path(entry["config"])
    checkpoint_path = _repo_path(entry["checkpoint"])
    if not config_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("The model config or checkpoint is missing.")

    config_dir = str((ROOT / "configs" / "sidewalk").resolve())
    if config_dir not in sys.path:
        sys.path.insert(0, config_dir)

    from mmengine.config import Config
    from mmdet.apis import DetInferencer

    model_config = Config.fromfile(str(config_path))
    model_config.model.test_cfg.rcnn.score_thr = 0.0

    _INFERENCER = DetInferencer(
        model=model_config,
        weights=str(checkpoint_path),
        device=device,
        show_progress=False,
    )
    _INFERENCER_KEY = key
    return _INFERENCER


def _safe_csv_text(value: str) -> str:
    if value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _read_uploaded_image(uploaded_file: Any, index: int) -> tuple[bytes, str, str]:
    original_name = secure_filename(uploaded_file.filename or "")
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Upload only JPG, JPEG, or PNG images.")

    content = uploaded_file.stream.read(MAX_FILE_BYTES + 1)
    if len(content) > MAX_FILE_BYTES:
        raise ValueError(f"Each image must be smaller than {MAX_FILE_BYTES // (1024 * 1024)} MB.")

    try:
        with Image.open(io.BytesIO(content)) as image:
            image_format = image.format
            width, height = image.size
            if image_format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Upload only valid JPEG or PNG images.")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed the 40-megapixel limit.")
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("One of the uploaded files is not a valid image.") from exc

    expected_extension = ALLOWED_IMAGE_FORMATS[image_format]
    compatible_extensions = {".jpg", ".jpeg"} if image_format == "JPEG" else {".png"}
    if extension not in compatible_extensions:
        raise ValueError("The file extension does not match the image format.")

    if not original_name:
        original_name = f"image_{index + 1}{expected_extension}"
    return content, original_name, expected_extension


def _prediction_rows(
    prediction: dict[str, Any],
    original_name: str,
    model_name: str,
    class_names: list[str],
    confidence: float,
) -> tuple[list[list[Any]], int]:
    labels = prediction.get("labels", [])
    scores = prediction.get("scores", [])
    boxes = prediction.get("bboxes", [])
    rows: list[list[Any]] = []

    for label, score, box in zip(labels, scores, boxes):
        score = float(score)
        if score < confidence:
            continue
        label = int(label)
        class_name = class_names[label] if 0 <= label < len(class_names) else str(label)
        coordinates = [round(float(value), 2) for value in box[:4]]
        rows.append([
            _safe_csv_text(original_name),
            model_name,
            class_name,
            round(score, 6),
            *coordinates,
            "",
        ])

    if not rows:
        rows.append([
            _safe_csv_text(original_name),
            model_name,
            "",
            "",
            "",
            "",
            "",
            "",
            0,
        ])
    else:
        count = len(rows)
        for row in rows:
            row[-1] = count
    return rows, len(rows) if rows[0][-1] != 0 else 0


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/models")
def list_models():
    return jsonify({"models": [_model_status(entry) for entry in MODEL_CATALOG]})


@app.get("/api/devices")
def list_devices():
    return jsonify({"devices": _available_devices()})


@app.post("/api/detect")
def detect():
    model_id = request.form.get("model", "")
    entry = _model_entry(model_id)
    if entry is None:
        return jsonify({"error": "Select a model from the list."}), 400

    try:
        confidence = float(request.form.get("confidence", "0.35"))
    except ValueError:
        return jsonify({"error": "Confidence must be a number between 0 and 1."}), 400
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        return jsonify({"error": "Confidence must be between 0 and 1."}), 400

    requested_device = request.form.get("device", "cpu")
    devices = _available_devices()
    if requested_device not in {device["id"] for device in devices}:
        return jsonify({"error": "The selected device is unavailable."}), 400

    files = [file for file in request.files.getlist("images") if file.filename]
    if not files:
        return jsonify({"error": "Choose at least one image to analyze."}), 400
    if len(files) > MAX_FILES_PER_REQUEST:
        return jsonify({"error": f"Upload no more than {MAX_FILES_PER_REQUEST} images at a time."}), 400

    try:
        uploads = [
            _read_uploaded_image(uploaded_file, index)
            for index, uploaded_file in enumerate(files)
        ]
        model_status = _model_status(entry)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if sum(len(upload[0]) for upload in uploads) > MAX_TOTAL_FILE_BYTES:
        return jsonify({"error": "The combined image size must be no more than 120 MB."}), 413

    if not model_status["available"]:
        return jsonify({
            "error": (
                "This model is not ready. Check that its config exists and add "
                f"the checkpoint at {entry['checkpoint']}."
            )
        }), 409

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    run_dir = RUNS_DIR / run_id
    input_dir = run_dir / "input"
    input_dir.mkdir(parents=True)

    input_paths: list[str] = []
    originals: list[str] = []
    for index, (content, original_name, extension) in enumerate(uploads):
        input_path = input_dir / f"image_{index + 1:02d}{extension}"
        input_path.write_bytes(content)
        input_paths.append(str(input_path))
        originals.append(original_name)
    del uploads

    try:
        csv_path = run_dir / "summary.csv"
        result_items = []
        with _INFERENCE_LOCK:
            inferencer = _get_inferencer(entry, requested_device)
            with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([
                    "image",
                    "model",
                    "class",
                    "confidence",
                    "x_min",
                    "y_min",
                    "x_max",
                    "y_max",
                    "detections_in_image",
                ])

                for index, (input_path, original_name) in enumerate(
                    zip(input_paths, originals)
                ):
                    output = inferencer(
                        inputs=[input_path],
                        batch_size=1,
                        return_vis=True,
                        no_save_vis=True,
                        pred_score_thr=confidence,
                    )
                    predictions = output.get("predictions", [])
                    visualizations = output.get("visualization") or []
                    if len(predictions) != 1 or len(visualizations) != 1:
                        raise RuntimeError(
                            f"The inference engine returned an incomplete result for {original_name}."
                        )
                    prediction = predictions[0]
                    visualization = visualizations[0]
                    rows, detection_count = _prediction_rows(
                        prediction,
                        original_name,
                        entry["name"],
                        entry["classes"],
                        confidence,
                    )
                    writer.writerows(rows)

                    image_name = f"result_{index + 1:02d}.jpg"
                    Image.fromarray(visualization).convert("RGB").save(
                        run_dir / image_name,
                        format="JPEG",
                        quality=92,
                    )
                    result_items.append({
                        "name": original_name,
                        "image_url": f"/results/{run_id}/{image_name}",
                        "download_url": f"/results/{run_id}/{image_name}?download=1",
                        "detection_count": detection_count,
                    })

        archive_path = run_dir / "annotated_images.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for index in range(len(result_items)):
                image_path = run_dir / f"result_{index + 1:02d}.jpg"
                archive.write(image_path, arcname=f"detected_{index + 1:03d}.jpg")

        return jsonify({
            "run_id": run_id,
            "model": entry["name"],
            "device": requested_device,
            "confidence": confidence,
            "images": result_items,
            "csv_url": f"/results/{run_id}/summary.csv",
            "images_zip_url": f"/results/{run_id}/annotated_images.zip",
            "detection_count": sum(item["detection_count"] for item in result_items),
        })
    except (ImportError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        app.logger.exception("Inference failed for run %s", run_id)
        shutil.rmtree(run_dir, ignore_errors=True)
        return jsonify({"error": f"Inference failed: {exc}"}), 500
    finally:
        shutil.rmtree(input_dir, ignore_errors=True)


@app.get("/results/<run_id>/<path:filename>")
def result_file(run_id: str, filename: str):
    try:
        uuid.UUID(hex=run_id)
    except ValueError:
        abort(404)
    if Path(filename).name != filename:
        abort(404)
    run_dir = RUNS_DIR / run_id
    if not run_dir.is_dir():
        abort(404)
    if filename == "summary.csv":
        return send_file(
            run_dir / filename,
            mimetype="text/csv",
            as_attachment=True,
            download_name="cb_ms_rcnn_summary.csv",
        )
    if filename == "annotated_images.zip":
        archive_path = run_dir / filename
        if not archive_path.is_file():
            abort(404)
        return send_file(
            archive_path,
            mimetype="application/zip",
            as_attachment=True,
            download_name="cb_ms_rcnn_annotated_images.zip",
        )
    if not filename.startswith("result_") or Path(filename).suffix.lower() not in {".jpg", ".png"}:
        abort(404)
    return send_from_directory(
        run_dir,
        filename,
        mimetype="image/jpeg",
        as_attachment=request.args.get("download") == "1",
        download_name=filename,
    )


@app.errorhandler(RequestEntityTooLarge)
def request_too_large(_error):
    return jsonify({"error": "The upload is too large. Reduce the number or size of images."}), 413


def remove_expired_runs() -> None:
    if not RUNS_DIR.is_dir():
        return
    cutoff = time.time() - RUN_RETENTION_SECONDS
    for run_dir in RUNS_DIR.iterdir():
        if run_dir.is_dir() and run_dir.stat().st_mtime < cutoff:
            shutil.rmtree(run_dir)


if __name__ == "__main__":
    remove_expired_runs()
    app.run(host="127.0.0.1", port=7860, threaded=False, debug=False)
