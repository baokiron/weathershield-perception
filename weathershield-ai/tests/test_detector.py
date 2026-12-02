import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from config import load_settings
from detector import Detector

NAMES = {0: "car", 1: "person", 2: "rider", 3: "dog"}
MODEL = Path(__file__).resolve().parent.parent / "models" / "best.onnx"


class FakeSession:
    """Mimics onnxruntime.InferenceSession: returns a fixed raw output for any input."""

    def __init__(self, channels: int = 8):
        self.channels = channels
        self.shapes: list[tuple] = []  # first entry is the 16:9 warm-up
        self.active = 0
        self.max_active = 0

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _outputs, feed):
        self.active += 1
        try:
            self.max_active = max(self.max_active, self.active)
            self.shapes.append(feed["images"].shape)
            # letterboxed 1280x720 -> 640x384 (pad top 12): one box per class around (100,162) 100x100
            boxes = np.tile([[100, 162, 100, 100]], (4, 1)).astype(np.float32)
            boxes[:, 0] += np.arange(4) * 150  # spread them out so NMS keeps all
            scores = np.eye(4, dtype=np.float32) * 0.87654
            threading.Event().wait(0.01)
            return [np.hstack([boxes, scores]).T[None][:, : self.channels]]
        finally:
            self.active -= 1


@pytest.fixture
def settings(monkeypatch):
    for name in ("MODEL_PATH", "IMG_SIZE", "CONF_THRESHOLD"):
        monkeypatch.delenv(name, raising=False)
    return load_settings()


def test_from_session_warms_up_on_a_16_9_frame(settings):
    session = FakeSession()
    Detector.from_session(session, NAMES, "fake.onnx", settings)
    assert session.shapes == [(1, 3, 384, 640)]


def test_predict_maps_aliases_filters_classes_and_restores_coordinates(settings):
    session = FakeSession()
    detector = Detector.from_session(session, NAMES, "fake.onnx", settings)
    detector.predict(np.zeros((1080, 810, 3), np.uint8))
    assert session.shapes[-1] == (1, 3, 640, 480)  # portrait input -> its own letterbox shape
    detections = detector.predict(np.zeros((720, 1280, 3), np.uint8))
    assert session.shapes[-1] == (1, 3, 384, 640)
    assert [d["class"] for d in detections] == ["car", "pedestrian", "rider"]  # "dog" dropped
    assert detections[0] == {"box": [100.0, 200.0, 300.0, 400.0], "confidence": 0.8765, "class": "car"}


def test_from_session_rejects_mismatched_class_count(settings):
    with pytest.raises(ValueError, match="channels"):
        Detector.from_session(FakeSession(channels=7), NAMES, "fake.onnx", settings)


def test_inference_is_serialised_by_the_lock(settings):
    session = FakeSession()
    detector = Detector.from_session(session, NAMES, "fake.onnx", settings)
    image = np.zeros((720, 1280, 3), np.uint8)
    threads = [threading.Thread(target=detector.predict, args=(image,)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert session.max_active == 1


def test_load_raises_for_missing_model(settings, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "models/does-not-exist.onnx")
    with pytest.raises(FileNotFoundError):
        Detector.load(load_settings())


@pytest.mark.skipif(not MODEL.is_file(), reason="models/best.onnx not present")
def test_real_model_loads_and_detects(settings, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("MODEL_PATH", str(MODEL))
    detector = Detector.load(load_settings())
    assert detector.names == {0: "car", 1: "pedestrian", 2: "rider", 3: "traffic light"}
    assert detector.predict(np.full((480, 640, 3), 90, np.uint8)) == []
