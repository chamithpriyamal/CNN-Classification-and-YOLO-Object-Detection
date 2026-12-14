"""Cat-mug detector: run the fine-tuned YOLO11n on images (Member 4, Chamith; Deep Learning Final Project 2026).

Training and evaluation are in notebooks/yolo11n.ipynb. The weights (yolo_best.pt) are not in git.

Usage (from the repo folder):
    pip install ultralytics
    python predict.py path/to/image_or_folder [--weights frontend/models/yolo_best.pt] [--conf 0.25] [--imgsz 640]

It prints every box with its confidence and saves annotated images to predictions/.
Use the same --imgsz the model was trained with (640 for the submitted model, see notebooks/outputs/yolo/run_record.csv).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description="Detect the black cat-face mug with YOLO11n")
    ap.add_argument("source", help="image file or folder of images")
    ap.add_argument("--weights", default="frontend/models/yolo_best.pt")
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence for a box")
    ap.add_argument("--imgsz", type=int, default=640, help="inference size, same as training")
    ap.add_argument("--out", default="predictions", help="folder for annotated images")
    a = ap.parse_args()

    model = YOLO(a.weights)
    results = model.predict(a.source, conf=a.conf, imgsz=a.imgsz, save=True,
                            project=str(Path(a.out).resolve().parent), name=Path(a.out).name, exist_ok=True, verbose=False)
    for r in results:
        name = Path(r.path).name
        if len(r.boxes) == 0:
            print(f"{name}: no cat mug (conf >= {a.conf})")
        for box, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            x1, y1, x2, y2 = (round(v) for v in box)
            print(f"{name}: cat_mug  conf={conf:.2f}  box=({x1}, {y1}, {x2}, {y2})")
    print(f"Annotated images saved in {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
