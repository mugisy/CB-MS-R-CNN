# Browser inference

The root `index.html` page runs the exported CB-MS R-CNN ONNX model locally in a
WebAssembly CPU runtime, with WebGPU acceleration when the browser supports it.
Images and model weights are not uploaded. ONNX Runtime Web and the ZIP utility
load from public CDNs, so the page needs an internet connection.

## Run locally

From the repository root, start a static web server:

```powershell
python -m http.server 8000
```

Open [http://localhost:8000](http://localhost:8000), select the CB-MS R-CNN `.onnx` file,
then add JPG, JPEG, or PNG images and choose a confidence threshold. The page
creates annotated PNGs and a CSV summary; individual images, the CSV, or a ZIP
of all results can be downloaded.

The page can also be hosted with GitHub Pages by publishing the repository root.
The ONNX model is not included in this repository; provide the exported model
file separately. A model file can be large, so distribute it through a
GitHub Release or another suitable model-hosting service rather than committing
it to the repository.

## Limits and model status

- Up to 100 images per run, 20 MB per image, 120 MB combined, and 40 megapixels
  per image. Images are processed one at a time.
- CPU inference is always available. WebGPU is offered when supported; the page
  retries model loading on CPU if WebGPU model loading fails.
- The current CB-MS R-CNN ONNX export is experimental. MMDeploy did not support the
  configured Soft-NMS, so the export uses a hard-NMS approximation. Its
  detection parity with the PyTorch reference model has not been established. Validate
  results against the reference model before operational use.
