"""YOLOv8 detector backed by ONNX Runtime (CPU); returns clean detections for the API."""

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from config import Settings
from yolo_onnx import decode, letterbox, parse_names, to_blob

logger = logging.getLogger(__name__)

ALLOWED_CLASSES = frozenset({"car", "pedestrian", "rider", "traffic light"})
CLASS_ALIASES = {"person": "pedestrian"}  # a COCO-style model names a pedestrian "person"


def _session_options(threads: int) -> Any:
    import onnxruntime as ort  # heavy import, kept out of module import time

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False  # input shapes vary with the image aspect ratio
    return options


@dataclass(frozen=True)
class Detector:
    session: Any
    input_name: str
    names: dict[int, str]
    model_name: str
    settings: Settings
    # one inference at a time: keeps RAM flat on a 512MB instance
    lock: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)

    @classmethod
    def load(cls, settings: Settings) -> "Detector":
        path = Path(settings.model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model not found at {path}")
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(path), _session_options(settings.ort_threads), providers=["CPUExecutionProvider"]
        )
        names = parse_names(session.get_modelmeta().custom_metadata_map.get("names"))
        return cls.from_session(session, names, path.name, settings)

    @classmethod
    def from_session(cls, session: Any, names: dict[int, str], model_name: str,
                     settings: Settings) -> "Detector":
        """Build from an existing session, validate output shape and warm up."""
        detector = cls(session, session.get_inputs()[0].name, names, model_name, settings)
        # warm up on a 16:9 dash-cam frame so the first real request does not pay shape setup cost
        warmup = np.zeros((settings.img_size * 9 // 16, settings.img_size, 3), np.uint8)
        channels = detector._infer(warmup)[0].shape[1]
        if channels != 4 + len(names):
            raise ValueError(f"Model outputs {channels} channels but has {len(names)} class names")
        logger.info("Loaded and warmed up model %s (%d classes)", model_name, len(names))
        return detector

    def _infer(self, image: np.ndarray) -> tuple[np.ndarray, Any]:
        boxed = letterbox(image, self.settings.img_size)
        with self.lock:
            output = self.session.run(None, {self.input_name: to_blob(boxed.image)})[0]
        return output, boxed

    def predict(self, image: np.ndarray) -> list[dict]:
        output, boxed = self._infer(image)
        found = decode(output, boxed, image.shape[:2], self.settings.conf_threshold,
                       self.settings.iou_threshold, self.settings.max_det)
        labelled = (
            (box, float(score), CLASS_ALIASES.get(self.names.get(int(c), ""), self.names.get(int(c), "")))
            for box, score, c in zip(found.boxes.tolist(), found.scores, found.classes, strict=True)
        )
        return [
            {"box": [round(v, 1) for v in box], "confidence": round(score, 4), "class": name}
            for box, score, name in labelled
            if name in ALLOWED_CLASSES
        ]
