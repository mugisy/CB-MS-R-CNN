import csv
import io
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from webapp import app as web_app


class FakeInferencer:
    def __call__(self, inputs, **kwargs):
        image_name = Path(inputs[0]).name
        if image_name != "image_01.png":
            prediction = {"labels": [], "scores": [], "bboxes": []}
        else:
            prediction = {
                "labels": [0, 1],
                "scores": [0.91, 0.2],
                "bboxes": [[1, 2, 6, 7], [2, 3, 5, 6]],
            }
        return {
            "predictions": [prediction],
            "visualization": [np.zeros((8, 8, 3), dtype=np.uint8)],
        }


class WebAppTests(unittest.TestCase):
    def setUp(self):
        web_app.app.config.update(TESTING=True)
        web_app._INFERENCER = None
        web_app._INFERENCER_KEY = None
        self.client = web_app.app.test_client()

    def _png_upload(self, name="road.png"):
        image_buffer = io.BytesIO()
        Image.new("RGB", (8, 8), color=(90, 90, 90)).save(image_buffer, format="PNG")
        image_buffer.seek(0)
        return image_buffer, name

    def test_homepage_and_model_catalog(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Sidewalk defect detection", response.data)

        catalog = self.client.get("/api/models").get_json()["models"]
        self.assertEqual(len(catalog), 7)
        self.assertTrue(all(model["config_exists"] for model in catalog))

    def test_inferencer_uses_the_uploaded_confidence_range(self):
        entry = web_app._model_entry("a0-baseline")
        original_repo_path = web_app._repo_path

        def repo_path(relative_path):
            if relative_path == entry["checkpoint"]:
                return Path(__file__)
            return original_repo_path(relative_path)

        with patch.object(web_app, "_repo_path", side_effect=repo_path), patch(
            "mmdet.apis.DetInferencer", return_value=object()
        ) as inferencer_class:
            web_app._get_inferencer(entry, "cpu")

        config = inferencer_class.call_args.kwargs["model"]
        self.assertEqual(config.model.test_cfg.rcnn.score_thr, 0.0)

    def test_rejects_non_image_upload(self):
        response = self.client.post(
            "/api/detect",
            data={
                "model": "a0-baseline",
                "device": "cpu",
                "confidence": "0.35",
                "images": (io.BytesIO(b"not an image"), "notes.txt"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("JPG, JPEG, or PNG", response.get_json()["error"])

    def test_accepts_up_to_one_hundred_images_per_request(self):
        entry = web_app._model_entry("a0-baseline")
        original_repo_path = web_app._repo_path

        def repo_path(relative_path):
            if relative_path == entry["checkpoint"]:
                return Path(__file__)
            return original_repo_path(relative_path)

        with patch.object(web_app, "_repo_path", side_effect=repo_path), patch.object(
            web_app, "_get_inferencer", return_value=FakeInferencer()
        ):
            response = self.client.post(
                "/api/detect",
                data={
                    "model": "a0-baseline",
                    "device": "cpu",
                    "confidence": "0.35",
                    "images": [self._png_upload(f"image_{index}.png") for index in range(100)],
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        run_id = response.get_json()["run_id"]
        self.assertEqual(len(response.get_json()["images"]), 100)
        self.addCleanup(
            shutil.rmtree,
            web_app.RUNS_DIR / run_id,
            ignore_errors=True,
        )

        response = self.client.post(
            "/api/detect",
            data={
                "model": "a0-baseline",
                "device": "cpu",
                "confidence": "0.35",
                "images": [self._png_upload(f"image_{index}.png") for index in range(101)],
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("100 images", response.get_json()["error"])

    def test_reports_when_checkpoint_is_missing(self):
        entry = web_app._model_entry("a0-baseline")
        with patch.object(
            web_app,
            "_model_status",
            return_value={**entry, "available": False},
        ):
            response = self.client.post(
                "/api/detect",
                data={
                    "model": "a0-baseline",
                    "device": "cpu",
                    "confidence": "0.35",
                    "images": [self._png_upload()],
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 409)
        self.assertIn(entry["checkpoint"], response.get_json()["error"])

    def test_inference_returns_annotated_images_and_csv(self):
        entry = web_app._model_entry("a0-baseline")
        original_repo_path = web_app._repo_path

        def repo_path(relative_path):
            if relative_path == entry["checkpoint"]:
                return Path(__file__)
            return original_repo_path(relative_path)

        with patch.object(web_app, "_repo_path", side_effect=repo_path), patch.object(
            web_app, "_get_inferencer", return_value=FakeInferencer()
        ):
            response = self.client.post(
                "/api/detect",
                data={
                    "model": "a0-baseline",
                    "device": "cpu",
                    "confidence": "0.5",
                    "images": [
                        self._png_upload("road.png"),
                        self._png_upload("clear_path.png"),
                    ],
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        result = response.get_json()
        self.addCleanup(
            shutil.rmtree,
            web_app.RUNS_DIR / result["run_id"],
            ignore_errors=True,
        )
        self.assertEqual(result["detection_count"], 1)
        self.assertEqual(len(result["images"]), 2)

        image_response = self.client.get(result["images"][0]["image_url"])
        self.assertEqual(image_response.status_code, 200)
        self.assertEqual(image_response.mimetype, "image/jpeg")
        image_response.close()
        download_response = self.client.get(result["images"][0]["download_url"])
        self.assertIn("attachment", download_response.headers["Content-Disposition"])
        download_response.close()

        csv_response = self.client.get(result["csv_url"])
        rows = list(csv.DictReader(io.StringIO(csv_response.get_data(as_text=True))))
        csv_response.close()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["class"], "crack")
        self.assertEqual(rows[0]["detections_in_image"], "1")
        self.assertEqual(rows[1]["detections_in_image"], "0")

        zip_response = self.client.get(result["images_zip_url"])
        self.assertEqual(zip_response.mimetype, "application/zip")
        with ZipFile(io.BytesIO(zip_response.get_data())) as archive:
            self.assertEqual(
                archive.namelist(),
                ["detected_001.jpg", "detected_002.jpg"],
            )
        zip_response.close()


if __name__ == "__main__":
    unittest.main()
