"""WeatherShield AI service: image -> OpenCV enhancement -> YOLOv8 -> JSON."""

import io
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from config import load_settings
from detector import Detector
from image_enhancer import WeatherMode, enhance

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("weathershield")
settings = load_settings()
Image.MAX_IMAGE_PIXELS = None  # resolution is limited by MAX_IMAGE_PIXELS below instead
# On ~0.1 CPU a queued request would only time out at the gateway, so reject extra work early
_busy = threading.BoundedSemaphore(settings.max_concurrent)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.detector = Detector.load(settings)
    except Exception:
        logger.exception("Model failed to load; /predict will return 503")
        app.state.detector = None
    yield


app = FastAPI(title="WeatherShield AI Service", version="0.1.0", lifespan=lifespan)


GENERIC_CONTENT_TYPES = frozenset({"", "application/octet-stream"})


@app.get("/health")
def health(request: Request) -> JSONResponse:
    detector = request.app.state.detector
    body = {
        "status": "ok" if detector else "model_not_ready",
        "model_loaded": detector is not None,
        "model": detector.model_name if detector else None,
    }
    return JSONResponse(body, status_code=200 if detector else 503)


def _decode_image(upload: UploadFile) -> np.ndarray:
    content_type = (upload.content_type or "").lower()
    if not content_type.startswith("image/") and content_type not in GENERIC_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="File must be an image (jpg, png, ...)")
    data = upload.file.read(settings.max_image_bytes + 1)
    if len(data) > settings.max_image_bytes:
        raise HTTPException(status_code=413, detail=f"Image exceeds {settings.max_image_mb:g}MB")
    _check_resolution(data)
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    return image


def _check_resolution(data: bytes) -> None:
    """Read only the header so a small file with a huge resolution cannot exhaust RAM."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
    except Exception:
        return  # not a format Pillow knows; cv2 decides below (400 if undecodable)
    if width * height > settings.max_image_pixels:
        raise HTTPException(
            status_code=413,
            detail=f"Image resolution {width}x{height} exceeds {settings.max_image_pixels:,} pixels",
        )


def _limit_size(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Downscale huge photos to protect RAM; returns the image and the factor to undo it."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= settings.max_image_side:
        return image, 1.0
    scale = settings.max_image_side / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))  # never 0 for thin images
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), 1.0 / scale


def _to_original_coords(detections: list[dict], factor: float) -> list[dict]:
    if factor == 1.0:
        return detections
    return [{**d, "box": [round(v * factor, 1) for v in d["box"]]} for d in detections]


@app.post("/predict")
def predict(
    request: Request,
    file: Annotated[UploadFile, File()],
    weather_mode: Annotated[WeatherMode, Form()] = WeatherMode.AUTO,
) -> dict:
    detector = request.app.state.detector
    if detector is None:
        raise HTTPException(status_code=503, detail="model_not_ready")
    if not _busy.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="busy", headers={"Retry-After": "5"})
    try:
        return _process(detector, _decode_image(file), weather_mode)
    finally:
        _busy.release()


def _process(detector: Detector, image: np.ndarray, weather_mode: WeatherMode) -> dict:
    started = time.perf_counter()
    try:
        working, factor = _limit_size(image)
        enhanced, weather = enhance(working, weather_mode)
        enhance_ms = (time.perf_counter() - started) * 1000
        detections = _to_original_coords(detector.predict(enhanced), factor)
    except Exception as exc:
        logger.exception("Processing failed")
        raise HTTPException(status_code=500, detail="Processing failed") from exc
    total_ms = (time.perf_counter() - started) * 1000
    return {
        "weather_type": weather.value,
        "detections": detections,
        "image_size": {"width": image.shape[1], "height": image.shape[0]},
        "timing_ms": {"enhance": round(enhance_ms, 1), "total": round(total_ms, 1)},
        "model": detector.model_name,
    }
