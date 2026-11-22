"""Cat-Mug demo app (Gradio).

Tabs:
  Predict  - upload a photo: CNN says Target Present/Absent, YOLO draws boxes.
  Webcam   - live YOLO boxes on the laptop camera.
  Results  - training curves, confusion matrices and the CNN vs YOLO table,
             read from the results/ folder.

Run:  python app.py            (uses config.yaml next to this file)
      python app.py --config other.yaml
Models that are missing are reported in the app instead of crashing it.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # quieter TensorFlow

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

# Import PyTorch (used by YOLO) BEFORE TensorFlow. Loading them the other way
# round can crash the app with "LLVM ERROR: ... registered more than once".
try:
    import torch  # noqa: F401
except Exception:
    pass

import gradio as gr

HERE = Path(__file__).resolve().parent

DEFAULT_CONFIG = {
    "cnn": {
        "model_path": "models/cnn.keras",
        "image_size": [224, 224],
        "rescale": "auto",
        "threshold": 0.5,
        "class_names": ["Target_Absent", "Target_Present"],
    },
    "yolo": {"model_path": "models/yolo_best.pt", "conf": 0.25, "iou": 0.45, "image_size": 640},
    "results": {"folder": "results"},
    "app": {
        "title": "Cat-Mug Detector",
        "subtitle": "Deep Learning Final Project 2026",
        "host": "127.0.0.1",
        "port": 7860,
        "share": False,
    },
}


# --------------------------------------------------------------------------- config

def load_config(path: Path) -> dict:
    cfg = {k: dict(v) for k, v in DEFAULT_CONFIG.items()}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        for section, values in user.items():
            if isinstance(values, dict):
                cfg.setdefault(section, {}).update(values)
    else:
        print(f"[config] {path} not found, using defaults")
    cfg["_base"] = path.resolve().parent
    return cfg


def resolve(cfg: dict, p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (cfg["_base"] / p)


# --------------------------------------------------------------------------- CNN

class CNNClassifier:
    def __init__(self, cfg: dict):
        c = cfg["cnn"]
        self.path = resolve(cfg, c["model_path"])
        self.size = tuple(int(x) for x in c["image_size"])  # (h, w)
        self.threshold = float(c["threshold"])
        self.names = list(c["class_names"])
        self.rescale_mode = str(c.get("rescale", "auto")).lower()
        self.model = None
        self.divide_by_255 = False
        self.status = ""
        self._load()

    def _load(self):
        if not self.path.exists():
            self.status = f"CNN model not found at `{self.path}`. Put the .keras file there or edit config.yaml."
            return
        try:
            import keras  # Keras 3 (comes with TensorFlow 2.16+)
        except Exception as e:  # pragma: no cover
            self.status = f"TensorFlow/Keras is not installed ({e})."
            return
        try:
            self.model = keras.models.load_model(self.path, compile=False)
        except Exception as e:
            self.status = f"Could not load CNN model `{self.path.name}`: {e}"
            self.model = None
            return
        has_rescaling = _has_rescaling_layer(self.model)
        if self.rescale_mode == "app":
            self.divide_by_255 = True
        elif self.rescale_mode == "model":
            self.divide_by_255 = False
        else:  # auto
            self.divide_by_255 = not has_rescaling
        where = "in the app (/255)" if self.divide_by_255 else "inside the model"
        self.status = (
            f"CNN loaded: `{self.path.name}` · input {self.size[0]}×{self.size[1]} · "
            f"pixel scaling {where}"
        )

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, img: Image.Image) -> tuple[str, dict]:
        """Return (verdict text, {class_name: probability})."""
        h, w = self.size
        x = np.asarray(img.convert("RGB").resize((w, h), Image.BILINEAR), dtype=np.float32)
        if self.divide_by_255:
            x = x / 255.0
        out = np.asarray(self.model.predict(x[None, ...], verbose=0)).reshape(-1)
        if out.size == 1:  # sigmoid: probability of class 1 (Target_Present)
            p_present = float(out[0])
            if p_present < 0 or p_present > 1:  # model returned a logit
                p_present = float(1 / (1 + np.exp(-p_present)))
            probs = {self.names[0]: 1 - p_present, self.names[1]: p_present}
        else:  # softmax over classes
            if not np.isclose(out.sum(), 1.0, atol=1e-3) or out.min() < 0:
                out = np.exp(out - out.max())
                out = out / out.sum()
            probs = {self.names[i] if i < len(self.names) else f"class_{i}": float(v) for i, v in enumerate(out)}
            p_present = probs.get(self.names[1], 0.0)
        present = p_present >= self.threshold
        label = self.names[1] if present else self.names[0]
        conf = p_present if present else 1 - p_present
        verdict = f"{'✅' if present else '❌'} {label.replace('_', ' ')} ({conf:.1%} confident)"
        return verdict, probs


def _has_rescaling_layer(model) -> bool:
    stack = list(getattr(model, "layers", []))
    while stack:
        layer = stack.pop()
        if layer.__class__.__name__ == "Rescaling":
            return True
        stack.extend(getattr(layer, "layers", []) or [])
    return False


# --------------------------------------------------------------------------- YOLO

class YOLODetector:
    def __init__(self, cfg: dict):
        y = cfg["yolo"]
        self.path = resolve(cfg, y["model_path"])
        self.default_conf = float(y["conf"])
        self.iou = float(y["iou"])
        self.imgsz = int(y["image_size"])
        self.model = None
        self.status = ""
        self._load()

    def _load(self):
        if not self.path.exists():
            self.status = f"YOLO weights not found at `{self.path}`. Put best.pt there or edit config.yaml."
            return
        try:
            from ultralytics import YOLO
        except Exception as e:  # pragma: no cover
            self.status = f"Ultralytics is not installed ({e})."
            return
        try:
            self.model = YOLO(str(self.path))
        except Exception as e:
            self.status = f"Could not load YOLO weights `{self.path.name}`: {e}"
            self.model = None
            return
        # Warm-up run: makes PyTorch finish loading before TensorFlow (see note at the top)
        # and makes the first real prediction faster.
        try:
            self.model.predict(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8), imgsz=self.imgsz, verbose=False)
        except Exception as e:
            print(f"[yolo] warm-up failed: {e}")
        names = ", ".join(str(v) for v in self.model.names.values())
        self.status = f"YOLO loaded: `{self.path.name}` · classes: {names}"

    @property
    def ready(self) -> bool:
        return self.model is not None

    def detect(self, img: Image.Image, conf: float) -> tuple[Image.Image, list[list]]:
        res = self.model.predict(
            np.asarray(img.convert("RGB"))[..., ::-1],  # ultralytics expects BGR numpy
            conf=conf, iou=self.iou, imgsz=self.imgsz, verbose=False,
        )[0]
        rows = []
        boxes = res.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                rows.append([self.model.names.get(int(k), str(k)), round(float(c), 3),
                             int(x1), int(y1), int(x2), int(y2)])
        return draw_boxes(img, rows), rows


def draw_boxes(img: Image.Image, rows: list[list]) -> Image.Image:
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    lw = max(2, round(min(out.size) / 150))
    font = _font(max(14, round(min(out.size) / 30)))
    color = (255, 64, 129)
    for name, c, x1, y1, x2, y2 in rows:
        d.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        text = f"{name} {c:.2f}"
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th - 2 * lw if y1 - th - 2 * lw > 0 else y1
        d.rectangle([x1, ty, x1 + tw + 2 * lw, ty + th + 2 * lw], fill=color)
        d.text((x1 + lw, ty + lw - tb[1]), text, fill="white", font=font)
    return out


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


# --------------------------------------------------------------------------- results

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def results_images(folder: Path) -> list[tuple[str, str]]:
    if not folder.exists():
        return []
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)
    return [(str(p), p.stem.replace("_", " ")) for p in files]


def results_table(folder: Path) -> pd.DataFrame | None:
    f = folder / "metrics.csv"
    if f.exists():
        try:
            return pd.read_csv(f)
        except Exception as e:
            print(f"[results] could not read {f}: {e}")
    return None


def cnn_curves(folder: Path):
    """Plot Keras CSVLogger output (results/cnn_history.csv) if present."""
    f = folder / "cnn_history.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    if "epoch" not in df:
        df["epoch"] = range(len(df))
    return _plot_pairs(df, "epoch", [("loss", "val_loss"), ("accuracy", "val_accuracy")], "CNN training")


def yolo_curves(folder: Path):
    """Plot Ultralytics results.csv (copy runs/detect/train/results.csv to results/yolo_results.csv)."""
    f = folder / "yolo_results.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    pairs = [("train/box_loss", "val/box_loss"), ("metrics/mAP50(B)", "metrics/mAP50-95(B)")]
    return _plot_pairs(df, "epoch", pairs, "YOLO training")


def _plot_pairs(df, x, pairs, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [p for p in pairs if any(c in df for c in p)]
    if not pairs:
        return None
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 3.6))
    axes = np.atleast_1d(axes)
    for ax, cols in zip(axes, pairs):
        for c in cols:
            if c in df:
                ax.plot(df[x], df[c], label=c, linewidth=2)
        ax.set_xlabel(x)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- UI

def build_app(cfg: dict) -> gr.Blocks:
    yolo = YOLODetector(cfg)  # load YOLO (PyTorch) first, see note at the top
    cnn = CNNClassifier(cfg)
    res_dir = resolve(cfg, cfg["results"]["folder"])
    a = cfg["app"]

    def status_md():
        lines = [f"- {'🟢' if cnn.ready else '🔴'} {cnn.status}",
                 f"- {'🟢' if yolo.ready else '🔴'} {yolo.status}"]
        return "\n".join(lines)

    def predict(img, conf):
        if img is None:
            return "Upload a photo first.", None, None, None
        verdict, probs, boxed, rows = "CNN model not loaded.", None, None, []
        if cnn.ready:
            verdict, probs = cnn.predict(img)
        if yolo.ready:
            t = time.perf_counter()
            boxed, rows = yolo.detect(img, conf)
            ms = (time.perf_counter() - t) * 1000
            n = len(rows)
            verdict += f"\n\nYOLO found **{n}** mug{'s' if n != 1 else ''} ({ms:.0f} ms)."
        else:
            verdict += "\n\nYOLO model not loaded."
        table = pd.DataFrame(rows, columns=["class", "conf", "x1", "y1", "x2", "y2"])
        return verdict, probs, boxed, table

    def webcam_frame(frame, conf):
        if frame is None or not yolo.ready:
            return frame
        boxed, _ = yolo.detect(Image.fromarray(frame), conf)
        return np.asarray(boxed)

    def load_results():
        imgs = results_images(res_dir)
        table = results_table(res_dir)
        note = ""
        if not res_dir.exists() or (not imgs and table is None):
            note = (f"No results yet. Put files in `{res_dir}`: PNG plots, `metrics.csv`, "
                    "`cnn_history.csv` (Keras CSVLogger) and `yolo_results.csv` (Ultralytics results.csv).")
        return note, cnn_curves(res_dir), yolo_curves(res_dir), table, imgs

    examples_dir = cfg["_base"] / "examples"
    examples = sorted(str(p) for p in examples_dir.glob("*") if p.suffix.lower() in IMG_EXT) if examples_dir.exists() else []

    with gr.Blocks(title=a["title"]) as demo:
        gr.Markdown(f"# 🐱☕ {a['title']}\n{a['subtitle']}")
        gr.Markdown(status_md())

        with gr.Tab("Predict"):
            with gr.Row():
                with gr.Column():
                    inp = gr.Image(type="pil", label="Photo", sources=["upload", "clipboard", "webcam"])
                    conf = gr.Slider(0.05, 0.95, value=yolo.default_conf, step=0.05, label="YOLO confidence threshold")
                    btn = gr.Button("Predict", variant="primary")
                    if examples:
                        gr.Examples(examples, inputs=inp)
                with gr.Column():
                    verdict = gr.Markdown(label="CNN result")
                    probs = gr.Label(label="CNN probabilities", num_top_classes=2)
                    boxed = gr.Image(type="pil", label="YOLO detections")
                    boxes = gr.Dataframe(label="Boxes (pixels)", interactive=False)
            btn.click(predict, [inp, conf], [verdict, probs, boxed, boxes])
            inp.upload(predict, [inp, conf], [verdict, probs, boxed, boxes])

        with gr.Tab("Webcam"):
            if not yolo.ready:
                gr.Markdown("🔴 YOLO model not loaded, so the webcam shows the raw camera only.")
            gr.Markdown("Allow camera access in the browser, then press record. Lower the size in "
                        "config.yaml (`yolo.image_size`) if it is slow.")
            with gr.Row():
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera")
                cam_out = gr.Image(label="Live detections")
            cam_conf = gr.Slider(0.05, 0.95, value=yolo.default_conf, step=0.05, label="YOLO confidence threshold")
            cam.stream(webcam_frame, [cam, cam_conf], cam_out, stream_every=0.2, concurrency_limit=1)

        with gr.Tab("Results"):
            refresh = gr.Button("Reload results folder")
            note = gr.Markdown()
            with gr.Row():
                cnn_plot = gr.Plot(label="CNN curves")
                yolo_plot = gr.Plot(label="YOLO curves")
            table = gr.Dataframe(label="CNN vs YOLO (results/metrics.csv)", interactive=False)
            gallery = gr.Gallery(label="Plots and confusion matrices", columns=3, height=520, object_fit="contain")
            outs = [note, cnn_plot, yolo_plot, table, gallery]
            refresh.click(load_results, None, outs)
            demo.load(load_results, None, outs)

    return demo


def main():
    ap = argparse.ArgumentParser(description="Cat-mug Gradio demo")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--share", action="store_true", help="make a temporary public link")
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    a = cfg["app"]
    demo = build_app(cfg)
    demo.launch(server_name=a["host"], server_port=int(a["port"]),
                share=bool(a["share"]) or args.share, inbrowser=True)


if __name__ == "__main__":
    main()
