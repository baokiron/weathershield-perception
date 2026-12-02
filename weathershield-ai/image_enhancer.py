"""OpenCV restoration pipeline: CLAHE (night), Dark Channel Prior (fog), Bilateral (rain)."""

from enum import Enum

import cv2
import numpy as np

NIGHT_BRIGHTNESS = 60.0
FOG_DARK_CHANNEL = 0.55
FOG_MAX_CONTRAST = 45.0
DCP_PATCH = 15
DCP_OMEGA = 0.95
DCP_MIN_TRANSMISSION = 0.1


class WeatherMode(str, Enum):
    AUTO = "auto"
    CLEAR = "clear"
    RAIN = "rain"
    FOG = "fog"
    NIGHT = "night"


def _dark_channel(image: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (DCP_PATCH, DCP_PATCH))
    return cv2.erode(np.min(image, axis=2), kernel)


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Brighten low-light frames by equalising the L channel in LAB space."""
    l_channel, a_channel, b_channel = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    merged = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def dehaze(image: np.ndarray) -> np.ndarray:
    """Remove fog with the Dark Channel Prior (He et al.)."""
    normalized = image.astype(np.float32) / 255.0
    dark = _dark_channel(normalized)
    top_k = max(dark.size // 1000, 1)
    brightest = np.argpartition(dark.ravel(), -top_k)[-top_k:]
    atmosphere = normalized.reshape(-1, 3)[brightest].max(axis=0)
    raw_transmission = 1.0 - DCP_OMEGA * _dark_channel(normalized / np.maximum(atmosphere, 1e-6))
    smooth_transmission = cv2.GaussianBlur(raw_transmission, (DCP_PATCH, DCP_PATCH), 0)
    transmission = np.maximum(smooth_transmission, DCP_MIN_TRANSMISSION)[..., None]
    restored = (normalized - atmosphere) / transmission + atmosphere
    return (np.clip(restored, 0.0, 1.0) * 255).astype(np.uint8)


def remove_rain_noise(image: np.ndarray) -> np.ndarray:
    """Smooth rain streaks while keeping object edges."""
    return cv2.bilateralFilter(image, d=7, sigmaColor=75, sigmaSpace=75)


def detect_weather(image: np.ndarray) -> WeatherMode:
    """Cheap heuristic: dark frames are night, bright low-contrast frames are fog."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) < NIGHT_BRIGHTNESS:
        return WeatherMode.NIGHT
    dark_level = float(_dark_channel(image.astype(np.float32) / 255.0).mean())
    if dark_level > FOG_DARK_CHANNEL and float(gray.std()) < FOG_MAX_CONTRAST:
        return WeatherMode.FOG
    return WeatherMode.CLEAR


_ENHANCERS = {
    WeatherMode.NIGHT: apply_clahe,
    WeatherMode.FOG: dehaze,
    WeatherMode.RAIN: remove_rain_noise,
}


def enhance(image: np.ndarray, mode: WeatherMode) -> tuple[np.ndarray, WeatherMode]:
    """Return a new enhanced image and the weather type that was applied."""
    weather = detect_weather(image) if mode == WeatherMode.AUTO else mode
    enhancer = _ENHANCERS.get(weather)
    return (enhancer(image) if enhancer else image.copy()), weather
