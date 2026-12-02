import numpy as np
import pytest

from yolo_onnx import DEFAULT_NAMES, Letterbox, decode, letterbox, nms, parse_names, to_blob


def _raw(boxes_cxcywh, class_scores):
    """Build a fake [1, 4 + nc, N] model output."""
    preds = np.hstack([np.array(boxes_cxcywh, np.float32), np.array(class_scores, np.float32)])
    return preds.T[None]


@pytest.mark.parametrize(
    "hw,expected", [((720, 1280), (384, 640)), ((1280, 720), (640, 384)), ((640, 640), (640, 640))]
)
def test_letterbox_pads_to_stride_multiple(hw, expected):
    boxed = letterbox(np.zeros((*hw, 3), np.uint8), 640)
    assert boxed.image.shape[:2] == expected
    assert boxed.image.shape[0] % 32 == 0 and boxed.image.shape[1] % 32 == 0


@pytest.mark.parametrize("hw", [(1, 1500), (2000, 1), (1, 1)])
def test_letterbox_handles_extremely_thin_images(hw):
    boxed = letterbox(np.zeros((*hw, 3), np.uint8), 640)
    assert min(boxed.image.shape[:2]) >= 32 and max(boxed.image.shape[:2]) == 640


def test_letterbox_scales_small_images_up_like_ultralytics():
    boxed = letterbox(np.zeros((100, 200, 3), np.uint8), 640)
    assert boxed.ratio == pytest.approx(3.2) and boxed.image.shape[:2] == (320, 640)


def test_letterbox_uses_grey_padding_and_reports_offsets():
    boxed = letterbox(np.full((720, 1280, 3), 255, np.uint8), 640)
    assert boxed.ratio == pytest.approx(0.5)
    assert boxed.pad == (0, 12)
    assert tuple(boxed.image[0, 0]) == (114, 114, 114)
    assert tuple(boxed.image[200, 300]) == (255, 255, 255)


def test_to_blob_converts_bgr_to_normalised_rgb_nchw():
    image = np.zeros((2, 2, 3), np.uint8)
    image[..., 0] = 255  # pure blue in BGR
    blob = to_blob(image)
    assert blob.shape == (1, 3, 2, 2) and blob.dtype == np.float32
    assert blob[0, 2].max() == pytest.approx(1.0)  # blue ends up in the last (B) channel of RGB
    assert blob[0, 0].max() == 0.0


def test_nms_suppresses_same_class_overlap_but_keeps_other_classes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    classes = np.array([0, 0, 1])
    assert nms(boxes, scores, classes, 0.5, 300).tolist() == [0, 2]


def test_nms_respects_max_det_and_empty_input():
    boxes = np.array([[0, 0, 1, 1], [5, 5, 6, 6], [9, 9, 10, 10]], np.float32)
    assert len(nms(boxes, np.array([0.9, 0.8, 0.7]), np.zeros(3, int), 0.5, 2)) == 2
    assert nms(np.empty((0, 4)), np.empty(0), np.empty(0, int), 0.5, 300).size == 0


def test_decode_round_trips_coordinates_to_original_image():
    boxed = Letterbox(np.zeros((384, 640, 3), np.uint8), 0.5, (0, 12))
    # original box (100, 200)-(300, 400) -> letterboxed centre (100, 162), size 100x100
    out = _raw([[100, 162, 100, 100], [50, 50, 10, 10]], [[0.1, 0.9, 0, 0], [0.1, 0.1, 0.1, 0.1]])
    found = decode(out, boxed, (720, 1280), 0.25, 0.5, 300)
    assert found.boxes.tolist() == [[100.0, 200.0, 300.0, 400.0]]
    assert found.classes.tolist() == [1]
    assert found.scores.tolist() == pytest.approx([0.9])


def test_decode_clips_to_image_and_handles_no_detections():
    boxed = Letterbox(np.zeros((640, 640, 3), np.uint8), 1.0, (0, 0))
    out = _raw([[5, 5, 20, 20]], [[0.8, 0, 0, 0]])
    assert decode(out, boxed, (640, 640), 0.25, 0.7, 300).boxes.tolist() == [[0.0, 0.0, 15.0, 15.0]]
    assert len(decode(_raw([[5, 5, 2, 2]], [[0.1, 0, 0, 0]]), boxed, (640, 640), 0.25, 0.7, 300).boxes) == 0


def test_parse_names_valid_missing_and_malicious():
    assert parse_names("{0: 'car', 1: 'rider'}") == {0: "car", 1: "rider"}
    assert parse_names(None) == DEFAULT_NAMES
    with pytest.raises(ValueError):
        parse_names("__import__('os').system('echo hacked')")
    with pytest.raises(ValueError):
        parse_names("['car', 'rider']")
