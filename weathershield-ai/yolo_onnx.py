"""Pre/post-processing for a YOLOv8 detection model exported to ONNX (no torch needed).

Mirrors ultralytics' inference path: minimal letterbox (pad to a multiple of the stride),
BGR->RGB, /255, NCHW; output [1, 4 + nc, N] -> confidence filter -> per-class NMS.
"""

import ast
from typing import NamedTuple

import cv2
import numpy as np

PAD_COLOR = (114, 114, 114)
MAX_WH = 7680          # class offset used to make NMS per-class (same as ultralytics)
MAX_CANDIDATES = 30000  # boxes considered by NMS after the confidence filter
DEFAULT_NAMES = {0: "car", 1: "pedestrian", 2: "rider", 3: "traffic light"}


class Letterbox(NamedTuple):
    image: np.ndarray
    ratio: float
    pad: tuple[int, int]  # (left, top)


class Detections(NamedTuple):
    boxes: np.ndarray    # (K, 4) xyxy in original-image pixels
    scores: np.ndarray   # (K,)
    classes: np.ndarray  # (K,) int


def letterbox(image: np.ndarray, size: int, stride: int = 32) -> Letterbox:
    """Resize so the long side equals `size`, then pad each side to a multiple of `stride`."""
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = max(1, round(width * ratio)), max(1, round(height * ratio))  # thin images
    pad_w, pad_h = ((size - new_w) % stride) / 2, ((size - new_h) % stride) / 2
    resized = (
        image if (new_w, new_h) == (width, height)
        else cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    )
    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_COLOR)
    return Letterbox(padded, ratio, (left, top))


def to_blob(image_bgr: np.ndarray) -> np.ndarray:
    """HWC BGR uint8 -> 1x3xHxW RGB float32 in [0, 1]."""
    rgb = image_bgr[..., ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(rgb, dtype=np.float32)[None] / 255.0


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
        iou_threshold: float, max_det: int) -> np.ndarray:
    """Greedy per-class NMS; returns kept indices ordered by descending score."""
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    shifted = boxes + classes[:, None].astype(boxes.dtype) * MAX_WH
    order = np.argsort(-scores, kind="stable")[:MAX_CANDIDATES]
    kept: list[int] = []
    while order.size and len(kept) < max_det:
        best, rest = order[0], order[1:]
        kept.append(int(best))
        order = rest[_iou(shifted[best], shifted[rest]) <= iou_threshold]
    return np.array(kept, dtype=np.int64)


def decode(output: np.ndarray, letterboxed: Letterbox, original_hw: tuple[int, int],
           conf_threshold: float, iou_threshold: float, max_det: int) -> Detections:
    """Turn raw [1, 4 + nc, N] output into NMS-filtered boxes in original-image pixels."""
    preds = output[0].T
    class_scores = preds[:, 4:]
    classes = class_scores.argmax(axis=1)
    scores = class_scores.max(axis=1)
    mask = scores > conf_threshold
    cx, cy, w, h = preds[mask, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    keep = nms(boxes, scores[mask], classes[mask], iou_threshold, max_det)
    left, top = letterboxed.pad
    height, width = original_hw
    restored = (boxes[keep] - np.array([left, top, left, top])) / letterboxed.ratio
    clipped = np.clip(restored, 0, [width, height, width, height])
    return Detections(clipped, scores[mask][keep], classes[mask][keep].astype(np.int64))


def parse_names(raw: str | None) -> dict[int, str]:
    """Parse the `names` metadata ultralytics writes into the ONNX file (a dict literal)."""
    if not raw:
        return dict(DEFAULT_NAMES)
    try:
        names = ast.literal_eval(raw)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Invalid class-name metadata: {raw!r}") from exc
    if not isinstance(names, dict) or not all(isinstance(k, int) and isinstance(v, str) for k, v in names.items()):
        raise ValueError(f"Class-name metadata must map int -> str, got {raw!r}")
    return names
