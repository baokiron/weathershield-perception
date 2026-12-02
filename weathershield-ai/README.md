# WeatherShield Perception: AI Engine Service

FastAPI service that restores a road image degraded by bad weather (OpenCV) and then
detects `car`, `pedestrian`, `rider` and `traffic light` with a YOLOv8s model
fine-tuned on BDD100K (clear / rain / fog / night). Inference runs on **ONNX Runtime (CPU)**,
with no PyTorch at runtime, so the container fits Render's free tier (512 MB RAM).

## Pipeline

```
image -> decode -> downscale (long side 640) -> weather enhancement -> letterbox -> YOLOv8s (ONNX) -> NMS -> JSON
                                     night: CLAHE on LAB L-channel
                                     fog:   Dark Channel Prior dehazing
                                     rain:  bilateral filter
                                     auto:  weather detected heuristically
```

## API

Interactive docs: `/docs`

### `GET /health`
`200 {"status":"ok","model_loaded":true,"model":"best.onnx"}`, or `503` while the model is not loaded.

### `POST /predict` (multipart/form-data)

| Field | Type | Notes |
|---|---|---|
| `file` | image (jpg/png) | max 10 MB |
| `weather_mode` | `auto` \| `clear` \| `rain` \| `fog` \| `night` | default `auto` |

```bash
curl -F "file=@road.jpg" -F "weather_mode=auto" https://<service-url>/predict
```

```json
{
  "weather_type": "night",
  "detections": [{"box": [667.3, 389.6, 809.7, 878.5], "confidence": 0.7761, "class": "pedestrian"}],
  "image_size": {"width": 1280, "height": 720},
  "timing_ms": {"enhance": 12.5, "total": 132.2},
  "model": "best.onnx"
}
```

Boxes are `[x1, y1, x2, y2]` in pixels of the original uploaded image.
Errors: `400` undecodable image, `413` too large, `415` not an image, `422` bad `weather_mode`,
`500` processing failed, `503` model not ready.

## Model

Training notebook, evaluation script and full results: [training/](training/README.md).

YOLOv8s fine-tuned on 2,000 BDD100K images (500 per weather condition), 20 epochs, imgsz 640,
then exported to ONNX (`models/best.onnx`, dynamic input shape). Detections match the
PyTorch model exactly (0 px box difference on the sample images) at `IOU_THRESHOLD=0.5`.

| Test set (bad weather) | Images | mAP50 |
|---|---|---|
| All (raw) | 213 | 0.415 |
| All (OpenCV enhanced) | 213 | 0.402 |
| Rain | 100 | 0.433 |
| Night | 100 | 0.409 |
| Fog | 13 | 0.331 |

Re-export after retraining (needs `ultralytics`, not part of the runtime image):

```bash
yolo export model=best.pt format=onnx imgsz=640 opset=17 simplify=True dynamic=True
```

## Performance (Render Free simulation: 0.1 CPU, 512 MB)

| Metric | Value |
|---|---|
| Image size | ~730 MB |
| Cold start | ~55 s |
| `/predict` (typical) | 6.5–7.7 s per image |
| `/predict` (worst seen) | ~15 s |
| Memory | ~240 MB |

Callers should use a timeout of at least 30 s and retry once, because Render Free spins the service down after inactivity.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | 7860 | HTTP port (Render sets this) |
| `MODEL_PATH` | models/best.onnx | ONNX model |
| `CONF_THRESHOLD` | 0.25 | minimum confidence |
| `IOU_THRESHOLD` | 0.5 | NMS IoU |
| `MAX_DET` | 300 | max detections per image |
| `MAX_IMAGE_MB` | 10 | upload limit |
| `IMG_SIZE` | 640 | model input (long side, multiple of 32) |
| `MAX_IMAGE_SIDE` | 640 | images are downscaled to this before enhancement |
| `ORT_THREADS` | 1 | ONNX Runtime threads |

## Run locally

```bash
docker build -t weathershield-ai .
docker run -p 7860:7860 weathershield-ai
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest --cov=.
```
