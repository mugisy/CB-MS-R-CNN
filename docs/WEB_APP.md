# Web inference

The repository includes a local Flask interface for running the configured
MMDetection models on uploaded sidewalk images. It returns an annotated image
for every input and a CSV containing the predicted class, confidence, bounding
box coordinates, and per-image detection count.

## Requirements and launch

Install MMDetection and the custom modules using [INSTALL.md](INSTALL.md).
Then activate that Python environment and install the project dependencies:

```bash
pip install -r requirements.txt
python webapp/app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The built-in Flask server
is intended for local use and testing.

## Add model checkpoints

Place each trained checkpoint in the repository's `checkpoints/` directory
using the filenames below. The corresponding configuration and class names are
registered in [`webapp/models.json`](../webapp/models.json).

| Model | Checkpoint |
| --- | --- |
| A0 — Mask R-CNN baseline | `checkpoints/Mask_R-CNN_baseline.pth` |
| A1 — Vanilla copy-paste | `checkpoints/Vanilla_copy-paste.pth` |
| A2 — Class-balanced sampling | `checkpoints/a2_classbalanced.pth` |
| A3 — Context-aware copy-paste | `checkpoints/a3_context_aware.pth` |
| A4 — BCE + Dice mask loss | `checkpoints/a4_bce_dice.pth` |
| A5 — Seesaw + normalized head | `checkpoints/a5_seesaw_normed.pth` |
| A6 — Full CB-MS R-CNN | `checkpoints/CB-MS_R-CNN.pth` |

Models without a checkpoint are shown as unavailable. Once a matching file is
present, refresh the browser page to make it selectable. If replacing a model
that is already loaded, restart the app to release the cached checkpoint.
Checkpoints must match the listed config and class order. Large checkpoint
files may exceed GitHub's regular file-size limit; use Git LFS or a separately
managed download process when appropriate.

## Inference options

- Upload up to 100 JPG, JPEG, or PNG images per request. Each file is limited
  to 20 MB and 40 megapixels; combined image files are limited to 120 MB (the
  HTTP request limit is 128 MB). Images are processed one at a time.
- Select a confidence threshold between 0 and 1. Detections below it are
  excluded from both the annotations and CSV.
- CPU is always available. If PyTorch detects CUDA, the device selector also
  offers the first GPU. CPU inference works without a CUDA-capable device but
  will generally be slower.
- The app keeps one selected model loaded at a time. Switching models or
  devices reloads the model.

Annotated results and the CSV are available in the results panel. Run files
are stored under `webapp/runs/`; runs older than 24 hours are cleaned up when
the app starts. Download an individual annotated image from its result card or
download all annotated images together as a ZIP archive.

Do not expose the built-in server directly to the public internet. A public
deployment needs a production WSGI server, authentication, HTTPS, resource
limits, and an appropriate policy for uploaded-image retention.
