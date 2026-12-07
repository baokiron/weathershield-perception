import sys

from ultralytics import YOLO


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit("Usage: python eval_model.py <weights.pt> <dataset_dir> <output_dir>")
    weights, data_dir, out_dir = sys.argv[1:4]
    model = YOLO(weights)
    suites = {
        "all_raw": f"{data_dir}/data.yaml",
        "all_enhanced": f"{data_dir}/data_enh.yaml",
        "rain": f"{data_dir}/data_rain.yaml",
        "fog": f"{data_dir}/data_fog.yaml",
        "night": f"{data_dir}/data_night.yaml",
    }
    for name, yaml in suites.items():
        m = model.val(data=yaml, split="test", imgsz=640, batch=16, plots=True,
                      project=out_dir, name=f"eval_{name}", exist_ok=True, verbose=False)
        print(f"\n== {name}: mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}  "
              f"P={m.box.mp:.3f}  R={m.box.mr:.3f}")
        for i, cls in enumerate(m.box.ap_class_index):
            print(f"   {m.names[int(cls)]:14s} AP50={m.box.ap50[i]:.3f}")


if __name__ == "__main__":
    main()
