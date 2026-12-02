import pytest

from config import load_settings

ENV_NAMES = ("MODEL_PATH", "CONF_THRESHOLD", "IOU_THRESHOLD", "MAX_DET", "MAX_IMAGE_MB",
             "IMG_SIZE", "MAX_IMAGE_SIDE", "MAX_IMAGE_PIXELS", "ORT_THREADS", "MAX_CONCURRENT")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_defaults():
    settings = load_settings()
    assert settings.model_path == "models/best.onnx"
    assert settings.max_image_bytes == 10 * 1024 * 1024
    assert (settings.img_size, settings.iou_threshold, settings.max_det, settings.ort_threads) == (640, 0.5, 300, 1)
    assert (settings.max_image_side, settings.max_image_pixels, settings.max_concurrent) == (640, 40_000_000, 1)


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("CONF_THRESHOLD", "0.5")
    monkeypatch.setenv("IMG_SIZE", "512")
    monkeypatch.setenv("ORT_THREADS", "2")
    settings = load_settings()
    assert (settings.conf_threshold, settings.img_size, settings.ort_threads) == (0.5, 512, 2)


@pytest.mark.parametrize(
    "name,value",
    [
        ("CONF_THRESHOLD", "abc"),
        ("CONF_THRESHOLD", "1.5"),
        ("IOU_THRESHOLD", "0"),
        ("MAX_DET", "0"),
        ("ORT_THREADS", "0"),
        ("MAX_CONCURRENT", "0"),
        ("MAX_IMAGE_PIXELS", "0"),
        ("MAX_IMAGE_MB", "0"),
        ("MAX_IMAGE_MB", "nan"),
        ("IMG_SIZE", "100"),
        ("MAX_IMAGE_SIDE", "320"),
    ],
)
def test_invalid_values_raise(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        load_settings()
