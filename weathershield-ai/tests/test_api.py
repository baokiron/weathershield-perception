import dataclasses

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main


class FakeDetector:
    model_name = "fake.onnx"

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.seen_shapes: list[tuple] = []

    def predict(self, image):
        if self.fail:
            raise RuntimeError("boom")
        self.seen_shapes.append(image.shape)
        h, w = image.shape[:2]
        return [{"box": [0.0, 0.0, w / 2, h / 2], "confidence": 0.9, "class": "car"}]


def _client(monkeypatch, detector):
    def load(_settings):
        if detector is None:
            raise FileNotFoundError("no model")
        return detector

    monkeypatch.setattr(main.Detector, "load", staticmethod(load))
    return TestClient(main.app)


def _jpeg(width=640, height=480, value=120):
    ok, data = cv2.imencode(".jpg", np.full((height, width, 3), value, np.uint8))
    assert ok
    return data.tobytes()


def _png(height, width):
    ok, data = cv2.imencode(".png", np.full((height, width, 3), 120, np.uint8))
    assert ok
    return data.tobytes()


def test_health_and_predict_happy_path(monkeypatch):
    with _client(monkeypatch, FakeDetector()) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "model": "fake.onnx"}
        body = client.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")},
                           data={"weather_mode": "night"}).json()
    assert body["weather_type"] == "night"
    assert body["image_size"] == {"width": 640, "height": 480}
    assert body["detections"][0]["class"] == "car"
    assert set(body["timing_ms"]) == {"enhance", "total"}


def test_large_image_is_downscaled_and_boxes_restored(monkeypatch):
    detector = FakeDetector()
    with _client(monkeypatch, detector) as client:
        body = client.post("/predict", files={"file": ("a.jpg", _jpeg(2560, 1440), "image/jpeg")},
                           data={"weather_mode": "clear"}).json()
    assert detector.seen_shapes[-1][:2] == (360, 640)  # enhanced and detected at model resolution
    assert body["detections"][0]["box"] == [0.0, 0.0, 1280.0, 720.0]  # but reported in original pixels


def test_octet_stream_is_accepted(monkeypatch):
    with _client(monkeypatch, FakeDetector()) as client:
        r = client.post("/predict", files={"file": ("a.bin", _jpeg(), "application/octet-stream")})
    assert r.status_code == 200


@pytest.mark.parametrize("payload,ctype,form,status", [
    (b"hello", "text/plain", {}, 415),
    (b"not really a png", "image/png", {}, 400),
    (None, "image/jpeg", {"weather_mode": "snow"}, 422),
])
def test_input_errors(monkeypatch, payload, ctype, form, status):
    with _client(monkeypatch, FakeDetector()) as client:
        r = client.post("/predict", files={"file": ("f", payload or _jpeg(), ctype)}, data=form)
    assert r.status_code == status


def test_too_large_upload_returns_413(monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, max_image_mb=0.0001))
    with _client(monkeypatch, FakeDetector()) as client:
        r = client.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 413


def test_huge_resolution_is_rejected_before_decoding(monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, max_image_pixels=640 * 480 - 1))
    with _client(monkeypatch, FakeDetector()) as client:
        r = client.post("/predict", files={"file": ("a.jpg", _jpeg(640, 480), "image/jpeg")})
    assert r.status_code == 413 and "resolution" in r.json()["detail"]


def test_extremely_thin_image_is_processed(monkeypatch):
    detector = FakeDetector()
    with _client(monkeypatch, detector) as client:
        r = client.post("/predict", files={"file": ("a.png", _png(1, 2000), "image/png")},
                        data={"weather_mode": "clear"})
    assert r.status_code == 200
    assert detector.seen_shapes[-1][:2] == (1, 640)


def test_busy_service_returns_429(monkeypatch):
    with _client(monkeypatch, FakeDetector()) as client:
        assert main._busy.acquire(blocking=False)
        try:
            r = client.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
        finally:
            main._busy.release()
        assert r.status_code == 429 and r.headers["retry-after"] == "5"
        assert client.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}).status_code == 200


def test_model_not_loaded_returns_503(monkeypatch):
    with _client(monkeypatch, None) as client:
        assert client.get("/health").status_code == 503
        r = client.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 503


def test_inference_failure_returns_500(monkeypatch):
    with _client(monkeypatch, FakeDetector(fail=True)) as client:
        r = client.post("/predict", files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 500 and r.json() == {"detail": "Processing failed"}
