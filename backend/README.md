# RetinaGuard AI backend

FastAPI service that runs the trained RetinaGuard models on an uploaded fundus image.

## Run

From the `backend` folder:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive API docs: http://127.0.0.1:8000/docs

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service status and loaded checkpoints |
| GET | `/api/models` | Available models and their input sizes |
| POST | `/api/predict` | Upload a fundus image and get the screening result |

`POST /api/predict` accepts multipart form data:

| Field | Default | Description |
| --- | --- | --- |
| `file` | required | Fundus image: PNG, JPG, JPEG, WEBP, BMP, or TIFF |
| `model` | `baseline_224` | `baseline_224`, `exp01_384`, or `exp02_coral` |
| `conf_threshold` | `0.75` | Confidence below this value returns `ABSTAIN` |
| `other_threshold` | `0.5` | Other-abnormality probability above this value sets the flag |

Query parameter `include_images=false` omits the base64 images.

The response includes the decision, DR grade, confidence, class probabilities, other-abnormality result, recommendation, image-quality checks, and base64 PNG versions of the original image, Grad-CAM overlay, and heatmap.

## Models

| ID | Checkpoint | Input | Validation QWK |
| --- | --- | --- | --- |
| `baseline_224` | `retinaguard_baseline_224_corrected.pth` | 224 | 0.8926 |
| `exp01_384` | `retinaguard_exp01_384.pth` | 384 | 0.8881 |
| `exp02_coral` | `retinaguard_exp02_coral.pth` | 384 | 0.8949 |

The default is the corrected 224 px baseline, which is the checkpoint used by the notebook inference example. Its confidence is the maximum softmax probability. CORAL confidence follows the notebook rule, which uses the maximum of its four threshold probabilities.

Checkpoints are read from `../checkpoints`.
