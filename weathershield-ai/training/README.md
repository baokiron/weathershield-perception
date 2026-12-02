# Model training: YOLOv8s on BDD100K (bad weather)

How `models/best.pt` / `models/best.onnx` were produced, and how to reproduce or improve them.

| File | Purpose |
|---|---|
| `WeatherShield_Train.ipynb` | End-to-end Colab notebook: data download, weather split, YOLO labels, training, evaluation |
| `eval_model.py` | Evaluation script (mAP per weather, raw vs. OpenCV-enhanced, confusion matrix, F1 curve) |
| `results/` | Plots from the training and evaluation runs (see below) |

## 1. Data

- **Source:** BDD100K (Berkeley DeepDrive). The official download servers were unavailable in
  Dec 2026, so the notebook pulls the public Kaggle mirror `solesensei/solesensei_bdd100k`
  (2018 label format; `person` is mapped to `pedestrian`). If the official zips are placed in
  `MyDrive/weathershield/raw/`, the notebook uses those instead (2020 `det_20` labels).
- **Classes (4):** `car`, `pedestrian`, `rider`, `traffic light`.
- **Weather split** from image attributes (priority fog > rain > night > clear):
  `foggy` → fog, `rainy` → rain, `timeofday=night` → night, `clear` + `daytime` → clear.

| Split | Source | Images |
|---|---|---|
| train | BDD train | 1,600 (400 per weather) |
| val | BDD train | 400 (100 per weather) |
| test | BDD val (unseen) | 213 bad-weather images: 100 rain, 100 night, **13 fog** |

BDD100K contains very few foggy images, so the fog test set is small and its numbers are not
statistically reliable.

## 2. Training

Google Colab, Tesla T4, Ultralytics 8.4, PyTorch 2.14.

| Setting | Value |
|---|---|
| Base model | `yolov8s.pt` (COCO pretrained) |
| Epochs | 20 (early-stop patience 8) |
| Image size | 640 |
| Batch | 16 |
| Optimizer | AdamW, lr0 = 0.001, cosine LR |
| Augmentation | HSV shift (h 0.015, s 0.7, v 0.4), scale 0.5 |

![Training curves](results/training_curves.png)

Losses are still falling and validation mAP50 (≈0.48 at epoch 20) is still rising, so the model
had **not converged** after 20 epochs; longer training is the cheapest improvement.
Class balance of the training labels: [results/train_label_distribution.jpg](results/train_label_distribution.jpg).

## 3. Results (bad-weather test set, `eval_model.py` with Ultralytics `model.val` defaults)

| Suite | Images | mAP50 | mAP50-95 | P | R | car | pedestrian | rider | traffic light |
|---|---|---|---|---|---|---|---|---|---|
| **All (raw)** | 213 | **0.415** | 0.186 | 0.508 | 0.421 | 0.685 | 0.308 | 0.225 | 0.443 |
| All (OpenCV enhanced) | 213 | 0.402 | 0.184 | 0.519 | 0.392 | 0.671 | 0.333 | 0.206 | 0.398 |
| Rain | 100 | 0.433 | 0.200 | 0.575 | 0.401 | 0.691 | 0.339 | 0.255 | 0.448 |
| Night | 100 | 0.409 | 0.176 | 0.431 | 0.473 | 0.687 | 0.260 | 0.234 | 0.456 |
| Fog | 13 | 0.331 | 0.188 | 0.737 | 0.280 | 0.640 | 0.360 | 0.000 | 0.322 |

Inference speed on the T4 GPU: about 5 ms per image.

| Confusion matrix (normalized, all bad weather) | F1 curve |
|---|---|
| ![Confusion matrix](results/all_raw/confusion_matrix_normalized.png) | ![F1 curve](results/all_raw/F1_curve.png) |

More plots: [PR curve](results/all_raw/PR_curve.png),
[raw counts](results/all_raw/confusion_matrix.png),
[sample predictions](results/all_raw/sample_predictions.jpg) vs. [ground truth](results/all_raw/sample_ground_truth.jpg),
OpenCV-enhanced ([confusion](results/all_enhanced/confusion_matrix_normalized.png), [F1](results/all_enhanced/F1_curve.png), [PR](results/all_enhanced/PR_curve.png)),
and per weather: rain ([confusion](results/rain/confusion_matrix_normalized.png), [PR](results/rain/PR_curve.png)),
night ([confusion](results/night/confusion_matrix_normalized.png), [PR](results/night/PR_curve.png)),
fog ([confusion](results/fog/confusion_matrix_normalized.png), [PR](results/fog/PR_curve.png)).

**Observations**

- `car` is detected well (AP50 ≈ 0.69, 84% of cars matched in the confusion matrix);
  `pedestrian` and `rider` are weak (small objects, few samples).
- 30% of riders are predicted as `pedestrian`, which is the main class confusion
  (a rider is a person on a bike/motorbike, visually very close to a pedestrian).
- 16–30% of the objects in each class are missed entirely (predicted as background).
- Precision > recall: the model mostly *misses* small objects rather than producing false alarms.
- OpenCV enhancement helps `pedestrian` (+2.5 pts) but lowers overall mAP50 by 1.3 pts, most
  likely because the model was trained on raw images only.

## 4. Ideas to improve

1. Train at `imgsz=960` (small objects, especially traffic lights).
2. More data (e.g. 1,500 images per weather) and 40+ epochs.
3. Add OpenCV-enhanced images to the training set so the model matches the inference pipeline.
4. Evaluate enhanced images per weather to keep only filters that help.

## 5. Export for the service

The runtime image uses ONNX Runtime (no PyTorch). After retraining:

```bash
yolo export model=best.pt format=onnx imgsz=640 opset=17 simplify=True dynamic=True
cp best.pt best.onnx ../models/
```

The exported ONNX model gives the same detections as the PyTorch model (0 px box difference on
the sample images) with the service's default `IOU_THRESHOLD=0.5`.
