"""Runtime settings for the AI service, read once from environment variables."""

import math
import os
from dataclasses import dataclass


def _number_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Environment variable {name} must be finite, got {raw!r}")
    return value


@dataclass(frozen=True)
class Settings:
    model_path: str
    conf_threshold: float
    iou_threshold: float
    max_det: int
    max_image_mb: float
    img_size: int
    max_image_side: int
    max_image_pixels: int
    ort_threads: int
    max_concurrent: int

    @property
    def max_image_bytes(self) -> int:
        return int(self.max_image_mb * 1024 * 1024)


def _validate(settings: Settings) -> Settings:
    if not 0 < settings.conf_threshold < 1:
        raise ValueError("CONF_THRESHOLD must be between 0 and 1")
    if not 0 < settings.iou_threshold < 1:
        raise ValueError("IOU_THRESHOLD must be between 0 and 1")
    if min(settings.max_det, settings.ort_threads, settings.max_concurrent, settings.max_image_pixels) < 1:
        raise ValueError("MAX_DET, ORT_THREADS, MAX_CONCURRENT and MAX_IMAGE_PIXELS must be >= 1")
    if settings.max_image_mb <= 0:
        raise ValueError("MAX_IMAGE_MB must be > 0")
    if settings.img_size < 32 or settings.img_size % 32 != 0:
        raise ValueError("IMG_SIZE must be a multiple of 32 and >= 32")
    if settings.max_image_side < settings.img_size:
        raise ValueError("MAX_IMAGE_SIDE must be >= IMG_SIZE")
    return settings


def load_settings() -> Settings:
    return _validate(Settings(
        model_path=os.getenv("MODEL_PATH", "models/best.onnx"),
        conf_threshold=_number_env("CONF_THRESHOLD", 0.25),
        iou_threshold=_number_env("IOU_THRESHOLD", 0.5),  # ultralytics predict default
        max_det=int(_number_env("MAX_DET", 300)),
        max_image_mb=_number_env("MAX_IMAGE_MB", 10),
        img_size=int(_number_env("IMG_SIZE", 640)),
        # enhance at model resolution: the detector never sees more than IMG_SIZE anyway
        max_image_side=int(_number_env("MAX_IMAGE_SIDE", 640)),
        max_image_pixels=int(_number_env("MAX_IMAGE_PIXELS", 40_000_000)),  # ~120MB once decoded
        ort_threads=int(_number_env("ORT_THREADS", 1)),  # Render Free has ~0.1 CPU
        max_concurrent=int(_number_env("MAX_CONCURRENT", 1)),  # extra requests get 429
    ))
