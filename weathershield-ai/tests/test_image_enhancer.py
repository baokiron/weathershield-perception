import numpy as np
import pytest

from image_enhancer import WeatherMode, detect_weather, enhance


def _solid(value: int, size: int = 64) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_dark_frame_is_detected_as_night():
    assert detect_weather(_solid(20)) == WeatherMode.NIGHT


def test_bright_flat_frame_is_detected_as_fog():
    assert detect_weather(_solid(200)) == WeatherMode.FOG


def test_high_contrast_frame_is_clear():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, 32:] = 255
    assert detect_weather(image) == WeatherMode.CLEAR


@pytest.mark.parametrize("mode", [WeatherMode.NIGHT, WeatherMode.FOG, WeatherMode.RAIN, WeatherMode.CLEAR])
def test_enhance_keeps_shape_and_does_not_mutate_input(mode):
    rng = np.random.default_rng(0)
    original = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
    snapshot = original.copy()
    result, weather = enhance(original, mode)
    assert weather == mode
    assert result.shape == original.shape and result.dtype == np.uint8
    assert result is not original
    assert np.array_equal(original, snapshot)


def test_auto_mode_resolves_to_detected_weather():
    _, weather = enhance(_solid(10), WeatherMode.AUTO)
    assert weather == WeatherMode.NIGHT


def test_night_enhancement_brightens_dark_gradient():
    gradient = np.tile(np.linspace(0, 60, 64, dtype=np.uint8), (64, 1))
    image = np.dstack([gradient] * 3)
    result, _ = enhance(image, WeatherMode.NIGHT)
    assert result.mean() > image.mean()
