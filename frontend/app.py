"""Cat-Mug demo app (Gradio) for the final presentation.

Tabs (in presentation order):
  1 · Dataset       split table, per-member counts, sample photos with boxes, data.yaml   (Milestone 1)
  2 · Results       CNN baseline, CNN optimization, YOLO, CNN vs YOLO                     (Milestones 2-3)
  3 · Try it        CNN yes/no + probability next to YOLO boxes; hard test photos as one-click examples
  4 · Live webcam   live YOLO boxes on the laptop camera

All numbers and plots are read from files already in the repo (notebooks/outputs/,
pipeline/split_list_FINAL.csv, frontend/assets/). Nothing is retrained.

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
    "paths": {
        "outputs": "../notebooks/outputs",
        "assets": "assets",
        "examples": "examples",
        "split_csv": "../pipeline/split_list_FINAL.csv",
        "data_yaml": "../notebooks/outputs/yolo/data.yaml",
    },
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
        self.model, n_aug = _strip_augmentation(self.model, keras)
        has_rescaling = _has_rescaling_layer(self.model)
        if self.rescale_mode == "app":
            self.divide_by_255 = True
        elif self.rescale_mode == "model":
            self.divide_by_255 = False
        else:  # auto
            self.divide_by_255 = not has_rescaling
        where = "in the app (/255)" if self.divide_by_255 else "inside the model"
        self.status = (
            f"CNN loaded: `{self.path.name}` ({self.model.name}) · input {self.size[0]}×{self.size[1]} · "
            f"pixel scaling {where}" + (f" · {n_aug} augmentation layers switched off" if n_aug else "")
        )

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, img: Image.Image) -> tuple[str, dict]:
        """Return (verdict text, {class_name: probability})."""
        import keras
        h, w = self.size
        # Same resize as image_dataset_from_directory in the notebooks (bilinear, no antialias),
        # so the app gives the same probabilities as the notebook test run.
        x = np.asarray(img.convert("RGB"), dtype=np.float32)
        x = np.asarray(keras.ops.image.resize(x, (h, w), interpolation="bilinear", antialias=False))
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


def _strip_augmentation(model, keras):
    """Rebuild the CNN without its Random* augmentation layers.

    The optimized CNNs have RandomFlip/RandomRotation/... inside the model. The .keras file
    stores them with training=True, and newer Keras versions (3.15+) then keep augmenting at
    prediction time, so the same photo gives a different answer every time. Augmentation is
    only meant for training, so the app removes those layers. Works for a plain layer chain
    (input -> layers -> output), which is how all our CNNs are built.
    """
    layers = list(model.layers)
    aug = [l for l in layers if l.__class__.__name__.startswith("Random")]
    if not aug:
        return model, 0
    try:
        inp = keras.Input(shape=model.input_shape[1:])
        x = inp
        for layer in layers:
            if layer.__class__.__name__ in ("InputLayer",) or layer in aug:
                continue
            x = layer(x)
        clean = keras.Model(inp, x, name=model.name)
        return clean, len(aug)
    except Exception as e:  # pragma: no cover
        print(f"[cnn] could not remove augmentation layers ({e}); predictions may vary run to run")
        return model, 0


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


# --------------------------------------------------------------------------- result files

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}


class Files:
    """Finds the result files that are already in the repo (notebooks/outputs, pipeline, assets)."""

    def __init__(self, cfg: dict):
        p = cfg["paths"]
        self.out = resolve(cfg, p["outputs"])
        self.assets = resolve(cfg, p["assets"])
        self.split_csv = resolve(cfg, p["split_csv"])
        self.data_yaml = resolve(cfg, p["data_yaml"])
        self.extra = resolve(cfg, cfg["results"]["folder"])
        self.examples = resolve(cfg, p["examples"])

    def img(self, rel: str, base: Path | None = None) -> str | None:
        f = (base or self.out) / rel
        return str(f) if f.exists() else None

    def csv(self, rel: str, base: Path | None = None, **kw) -> pd.DataFrame | None:
        f = (base or self.out) / rel
        if not f.exists():
            return None
        try:
            return pd.read_csv(f, **kw)
        except Exception as e:
            print(f"[results] could not read {f}: {e}")
            return None


def gallery(*items: tuple[str | None, str]) -> list[tuple[str, str]]:
    return [(p, cap) for p, cap in items if p]


def missing(*names: str) -> str:
    return "*Not found: " + ", ".join(f"`{n}`" for n in names) + ". Run the notebook or `prepare_demo_assets.py`.*"


def round_df(df: pd.DataFrame | None, nd: int = 3) -> pd.DataFrame | None:
    if df is None:
        return None
    return df.round(nd)


def split_tables(f: Files):
    """Split table (pos/neg per split) and images per member, from pipeline/split_list_FINAL.csv."""
    if not f.split_csv.exists():
        return None, None
    df = pd.read_csv(f.split_csv)
    rows = []
    for name, part in [("train", df[df.split == "train"]), ("val", df[df.split == "val"]),
                       ("test", df[df.split == "test"]), ("all", df)]:
        rows.append({"split": name,
                     "positive (mug)": int((part.cls == "pos").sum()),
                     "negative (no mug)": int((part.cls == "neg").sum()),
                     "total": len(part),
                     "%": round(100 * len(part) / len(df), 1),
                     "sessions": part.session_group.nunique()})
    split = pd.DataFrame(rows)
    m = df.pivot_table(index="member", columns="split", values="file", aggfunc="count", fill_value=0)
    m = m.reindex(columns=["train", "val", "test"], fill_value=0)
    m["total"] = m.sum(axis=1)
    m["sessions"] = df.groupby("member")["session_group"].nunique()
    m.columns.name = None
    return split, m.reset_index()


def cnn_vs_yolo(f: Files) -> pd.DataFrame | None:
    rows = []
    final = f.csv("optimized_extra/test_metrics_extra.csv")
    if final is not None:
        r = final.iloc[0].to_dict()
        r["model"] = f"CNN {r['model']} (FINAL CNN)"
        rows.append(r)
    comp = f.csv("yolo/cnn_vs_yolo_test.csv")
    if comp is not None:
        for _, r in comp.iterrows():
            r = r.to_dict()
            if str(r["model"]).startswith("CNN"):
                r["model"] = "CNN opt_D (earlier model)"
            else:
                r["model"] = f"{r['model']} (FINAL detector)"
            rows.append(r)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    cols = ["model", "accuracy", "precision", "recall", "f1", "TN", "FP", "FN", "TP"]
    df = df[[c for c in cols if c in df.columns]]
    # YOLO first, then final CNN, then the earlier CNN
    order = df["model"].map(lambda m: 0 if "YOLO" in m else (1 if "FINAL" in m else 2))
    return df.assign(_o=order).sort_values("_o").drop(columns="_o").reset_index(drop=True).round(3)


def load_examples(f: Files) -> list[list[str]]:
    if not f.examples.exists():
        return []
    notes = {}
    csvf = f.examples / "examples.csv"
    if csvf.exists():
        for _, r in pd.read_csv(csvf).iterrows():
            truth = "mug present" if r["truth"] == "Target_Present" else "no mug"
            notes[r["file"]] = f"Truth: {truth}. {r['note']}"
        order = list(notes)
    else:
        order = []
    files = sorted((p for p in f.examples.glob("*") if p.suffix.lower() in IMG_EXT),
                   key=lambda p: (order.index(p.name) if p.name in order else 99, p.name))
    return [[str(p), notes.get(p.name, "Your own photo / unlabelled example.")] for p in files]


def other_results(folder: Path) -> list[tuple[str, str]]:
    if not folder.exists():
        return []
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)
    return [(str(p), p.stem.replace("_", " ")) for p in files]


# --------------------------------------------------------------------------- UI

CSS = """
.verdict-box {font-size: 1.15em}
footer {display: none !important}
"""


def build_app(cfg: dict) -> gr.Blocks:
    yolo = YOLODetector(cfg)  # load YOLO (PyTorch) first, see note at the top
    cnn = CNNClassifier(cfg)
    f = Files(cfg)
    a = cfg["app"]

    def status_md():
        lines = [f"- {'🟢' if cnn.ready else '🔴'} {cnn.status}",
                 f"- {'🟢' if yolo.ready else '🔴'} {yolo.status}"]
        return "\n".join(lines)

    def predict(img, conf):
        if img is None:
            return "Upload a photo or click an example.", None, "", None, None
        cnn_md, probs = "🔴 CNN model not loaded.", None
        if cnn.ready:
            t = time.perf_counter()
            verdict, probs = cnn.predict(img)
            cnn_md = f"### {verdict}\n*{(time.perf_counter() - t) * 1000:.0f} ms · whole-image yes/no answer, no location*"
        yolo_md, boxed, table = "🔴 YOLO model not loaded.", None, None
        if yolo.ready:
            t = time.perf_counter()
            boxed, rows = yolo.detect(img, conf)
            ms = (time.perf_counter() - t) * 1000
            n = len(rows)
            head = (f"✅ Cat mug found: **{n}** box{'es' if n != 1 else ''}" if n
                    else "❌ No cat mug found")
            yolo_md = f"### {head}\n*{ms:.0f} ms · confidence threshold {conf:.2f}*"
            table = pd.DataFrame(rows, columns=["class", "conf", "x1", "y1", "x2", "y2"])
        return cnn_md, probs, yolo_md, boxed, table

    def webcam_frame(frame, conf):
        if frame is None or not yolo.ready:
            return frame
        boxed, _ = yolo.detect(Image.fromarray(frame), conf)
        return np.asarray(boxed)

    examples = load_examples(f)
    split, per_member = split_tables(f)

    with gr.Blocks(title=a["title"]) as demo:
        gr.Markdown(f"# 🐱☕ {a['title']}\n{a['subtitle']} · detecting one specific object: "
                    "a black mug with a white cat face")
        with gr.Accordion("Model status", open=not (cnn.ready and yolo.ready)):
            gr.Markdown(status_md())

        # ------------------------------------------------------------ Dataset (M1)
        with gr.Tab("1 · Dataset"):
            gr.Markdown(
                "## Milestone 1 · Dataset (Member 1)\n"
                "**Target:** one specific black mug with a white cat face. **Positives** show the mug, "
                "**negatives** show the same kind of scenes without it (other mugs, black objects, clutter), "
                "so the models must learn *this* mug, not just 'a dark cup'.\n\n"
                "All four members took photos in their own places (sessions = one place/time). "
                "A whole session always goes to one split, so near-duplicate photos never leak from train into test.")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Train / val / test split (frozen, seed 42)")
                    if split is not None:
                        gr.Dataframe(split, interactive=False, wrap=True)
                    else:
                        gr.Markdown(missing("pipeline/split_list_FINAL.csv"))
                    gr.Markdown("### Images per member")
                    if per_member is not None:
                        gr.Dataframe(per_member, interactive=False)
                with gr.Column():
                    gr.Markdown(
                        "### Labels and folder structure\n"
                        "- **YOLO:** `Dataset/images/{train,val,test}` + `Dataset/labels/...`, one `.txt` per image, "
                        "one line per box: `0 x_center y_center width height` (0–1). "
                        "Negatives have an **empty** label file (no box = background).\n"
                        "- **CNN:** `Classification/{train,val,test}/{Target_Absent,Target_Present}` "
                        "(same images, same split).\n"
                        "- Images resized to max side 1280 px.")
                    gr.Markdown("### data.yaml")
                    yaml_text = f.data_yaml.read_text(encoding="utf-8") if f.data_yaml.exists() else "not found"
                    gr.Code(yaml_text, language="yaml")
            gr.Markdown("### Sample training photos (green = ground-truth box)")
            samples = sorted((f.assets / "dataset_samples").glob("*.jpg")) if f.assets.exists() else []
            if samples:
                gr.Gallery([(str(p), p.stem) for p in samples], columns=6, height=420,
                           object_fit="cover", show_label=False)
            else:
                gr.Markdown(missing("assets/dataset_samples/"))
            gt = f.img("yolo/gt_boxes_train_examples.png")
            if gt:
                gr.Image(gt, label="Box annotations check (from yolo11n.ipynb)", show_label=True, height=420)

        # ------------------------------------------------------------ Results (M2, M3)
        with gr.Tab("2 · Results"):
            with gr.Tabs():
                with gr.Tab("CNN baseline"):
                    gr.Markdown(
                        "## Milestone 2 · CNN baseline (Member 2)\n"
                        "Custom CNN from scratch: 4 × (Conv 3×3 + ReLU + MaxPool) with 32/64/128/128 filters → "
                        "Flatten → Dense 128 → Dense 1 (sigmoid). Input 224×224, `Rescaling(1/255)` inside the model. "
                        "Adam 1e-3, batch 16, 30 epochs, **no** regularisation.\n\n"
                        "**Diagnosis: overfitting.** Train accuracy hits 100% while validation loss climbs "
                        "from 0.53 (epoch 9) to 3.46.")
                    with gr.Row():
                        rr = f.csv("baseline/baseline_run_record.csv")
                        if rr is not None:
                            rr.columns = ["setting", "value"]
                            gr.Dataframe(rr, label="Run record", interactive=False)
                        vm = f.csv("baseline/baseline_val_metrics.csv")
                        gr.Dataframe(round_df(vm), label="Validation metrics (33 images)", interactive=False) \
                            if vm is not None else gr.Markdown(missing("baseline_val_metrics.csv"))
                    gr.Gallery(gallery(
                        (f.img("baseline/baseline_curves.png"), "Baseline loss / accuracy curves"),
                        (f.img("baseline/baseline_confusion_matrix_val.png"), "Confusion matrix (val)"),
                        (f.img("baseline/baseline_val_errors.png"), "Validation errors"),
                    ), columns=3, height=420, object_fit="contain", label="Baseline plots")

                with gr.Tab("CNN optimization"):
                    gr.Markdown(
                        "## Milestone 2 · CNN optimization (Member 3)\n"
                        "**Round 1** (`cnn_optimized.ipynb`): EarlyStopping (restore best weights) + "
                        "ModelCheckpoint for every run, then dropout, L2, data augmentation and a smaller "
                        "GlobalAveragePooling head. Selected on validation accuracy, then validation loss → **opt_D**.")
                    opt = f.csv("experiments_val.csv", base=f.assets / "cnn_opt")
                    gr.Dataframe(round_df(opt), label="Round 1 · validation results", interactive=False) \
                        if opt is not None else gr.Markdown(missing("assets/cnn_opt/experiments_val.csv"))
                    gr.Gallery(gallery(
                        (f.img("opt_curves.png", f.assets / "cnn_opt"), "Round 1 curves (dashed = best epoch)"),
                        (f.img("opt_D_test_confusion_matrix.png", f.assets / "cnn_opt"), "opt_D test confusion matrix (acc 0.909)"),
                        (f.img("opt_D_test_errors.png", f.assets / "cnn_opt"), "opt_D test errors"),
                    ), columns=3, height=380, object_fit="contain", label="Round 1 plots")
                    gr.Markdown(
                        "**Round 2** (`cnn_optimized_extra.ipynb`): starting from opt_D, change one thing at a "
                        "time: learning rate, batch size, ReduceLROnPlateau, SpatialDropout2D. "
                        "**D_bs8 (batch size 8) won on validation** (val acc 0.879, lowest val loss 0.399) and is "
                        "the **final CNN** used in this demo. On the test set it scored **0.848** (F1 0.839), "
                        "lower than opt_D's 0.909. The opt_D rerun itself only reached val 0.788, so part of "
                        "the gap is run-to-run variance on a very small dataset (1 test image ≈ 3%).")
                    ex = f.csv("optimized_extra/experiments_extra_val.csv")
                    if ex is not None:
                        ex = ex.drop(columns=[c for c in ("val_acc_epoch_jump",) if c in ex.columns])
                        gr.Dataframe(round_df(ex), label="Round 2 · validation results", interactive=False, wrap=True)
                    tm = f.csv("optimized_extra/test_metrics_extra.csv")
                    if tm is not None:
                        gr.Dataframe(round_df(tm), label="FINAL CNN · test set (33 images)", interactive=False)
                    gr.Gallery(gallery(
                        (f.img("optimized_extra/curves_extra.png"), "Round 2 curves"),
                        (f.img("optimized_extra/confusion_matrix_test_extra.png"), "D_bs8 test confusion matrix"),
                        (f.img("test_errors_D_bs8.jpg", f.assets / "cnn_final"), "D_bs8 test errors (1 FP, 4 FN)"),
                        (f.img("optimized_extra/plateau_lr.png"), "ReduceLROnPlateau learning rate"),
                    ), columns=4, height=380, object_fit="contain", label="Round 2 plots")

                with gr.Tab("YOLO"):
                    gr.Markdown(
                        "## Milestone 3 · YOLO object detection (Member 4)\n"
                        "Pretrained **YOLO11n** (COCO weights, 2.6M params, the smallest YOLO11) fine-tuned on our "
                        "1-class `data.yaml`. 100 epochs max, patience 30, AdamW lr 0.001 + cosine schedule, "
                        "batch 16, seed 42. Three runs compared on **validation** mAP50-95: "
                        "A_640 (image size 640), B_320 (size 320), C_640_rotaug (extra rotation + brightness). "
                        "**A_640 selected**, then tested once on the 33 test images.")
                    with gr.Row():
                        ev = f.csv("yolo/experiments_val.csv")
                        if ev is not None:
                            gr.Dataframe(ev, label="Runs · validation", interactive=False)
                        ytm = f.csv("yolo/test_metrics.csv")
                        if ytm is not None:
                            ytm = ytm[[c for c in ("model", "imgsz", "test_images", "test_boxes", "precision",
                                                   "recall", "mAP50", "mAP50_95") if c in ytm.columns]]
                            gr.Dataframe(ytm, label="A_640 · test set", interactive=False)
                    gr.Gallery(gallery(
                        (f.img("yolo/yolo_training_curves.png"), "Training curves (3 runs)"),
                        (f.img("yolo/test_eval/BoxPR_curve.png"), "Precision-recall curve (test)"),
                        (f.img("yolo/test_eval/confusion_matrix.png"), "Confusion matrix (test)"),
                    ), columns=3, height=380, object_fit="contain", label="YOLO plots")
                    gr.Markdown("### Successful and failed detections (test set)")
                    gr.Gallery(gallery(
                        (f.img("yolo/examples_correct.png"), "Correct detections"),
                        (f.img("yolo/examples_false.png"), "False positives: mortar bowl, navy laptop, silver laptop"),
                    ), columns=2, height=420, object_fit="contain", show_label=False)
                    per = f.csv("yolo/test_per_image.csv")
                    if per is not None:
                        gr.Dataframe(per[per["result"] != "correct"], interactive=False,
                                     label="Test images YOLO got wrong (all 3 are false alarms, no missed mug)")

                with gr.Tab("CNN vs YOLO"):
                    gr.Markdown(
                        "## CNN vs YOLO on the same 33 test images\n"
                        "To compare fairly, YOLO is turned into a yes/no answer: **'present' if it draws any box** "
                        "(confidence ≥ 0.25).")
                    cmp = cnn_vs_yolo(f)
                    gr.Dataframe(cmp, interactive=False) if cmp is not None else gr.Markdown(
                        missing("optimized_extra/test_metrics_extra.csv", "yolo/cnn_vs_yolo_test.csv"))
                    gr.Markdown(
                        "- **YOLO 0.909 vs final CNN 0.848.** YOLO never missed the mug (recall 1.0); the CNN "
                        "missed 4 (face turned away, far away, clutter).\n"
                        "- **Shared weakness:** the navy laptop fooled both. YOLO also drew weak boxes on a black "
                        "speckled mortar bowl and a silver laptop. Dark, rounded or shiny objects are the hard negatives.\n"
                        "- **YOLO also says *where*** the mug is, the CNN only says *if*.\n"
                        "- **Limitations:** 220 images, 33 test images (1 image ≈ 3%), photos from a few homes, "
                        "one object. Results would need a bigger, more varied test set to be trusted.")

                extra = other_results(f.extra)
                if extra:
                    with gr.Tab("Other files"):
                        gr.Gallery(extra, columns=3, height=520, object_fit="contain",
                                   label=f"Extra plots in {f.extra.name}/")

        # ------------------------------------------------------------ Predict
        with gr.Tab("3 · Try it"):
            gr.Markdown("Upload a photo or click a test example below. "
                        "Left: the **CNN** (final model D_bs8). Right: **YOLO11n** (A_640) with boxes.")
            with gr.Row():
                with gr.Column(scale=1):
                    inp = gr.Image(type="pil", label="Photo", sources=["upload", "clipboard", "webcam"], height=360)
                    note = gr.Textbox(label="About this example", interactive=False, lines=2)
                    conf = gr.Slider(0.05, 0.95, value=yolo.default_conf, step=0.05,
                                     label="YOLO confidence threshold")
                    btn = gr.Button("Predict", variant="primary")
                with gr.Column(scale=1):
                    gr.Markdown("#### CNN · is the mug in the photo?")
                    cnn_out = gr.Markdown(elem_classes="verdict-box")
                    probs = gr.Label(label="CNN probabilities", num_top_classes=2)
                with gr.Column(scale=1):
                    gr.Markdown("#### YOLO · where is the mug?")
                    yolo_out = gr.Markdown(elem_classes="verdict-box")
                    boxed = gr.Image(type="pil", label="YOLO detections", height=360)
                    boxes = gr.Dataframe(label="Boxes (pixels)", interactive=False)
            outs = [cnn_out, probs, yolo_out, boxed, boxes]
            if examples:
                gr.Examples(examples, inputs=[inp, note], outputs=outs,
                            fn=lambda img, _n, c=yolo.default_conf: predict(img, c),
                            run_on_click=True, cache_examples=False, examples_per_page=12,
                            label="Test-set examples (never seen in training). Hard cases included on purpose.")
            btn.click(predict, [inp, conf], outs)
            inp.upload(predict, [inp, conf], outs)
            conf.release(predict, [inp, conf], outs)

        # ------------------------------------------------------------ Webcam
        with gr.Tab("4 · Live webcam"):
            if not yolo.ready:
                gr.Markdown("🔴 YOLO model not loaded, so the webcam shows the raw camera only.")
            gr.Markdown("Live YOLO boxes on the laptop camera. Allow camera access in the browser, then press "
                        "record. Lower `yolo.image_size` in config.yaml (e.g. 320) if it is slow.")
            with gr.Row():
                cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera")
                cam_out = gr.Image(label="Live detections")
            cam_conf = gr.Slider(0.05, 0.95, value=yolo.default_conf, step=0.05, label="YOLO confidence threshold")
            cam.stream(webcam_frame, [cam, cam_conf], cam_out, stream_every=0.2, concurrency_limit=1)

    return demo


def main():
    ap = argparse.ArgumentParser(description="Cat-mug Gradio demo")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--share", action="store_true", help="make a temporary public link")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    a = cfg["app"]
    demo = build_app(cfg)
    kw = dict(server_name=a["host"], server_port=int(a["port"]),
              share=bool(a["share"]) or args.share, inbrowser=not args.no_browser)
    try:
        demo.launch(css=CSS, **kw)       # Gradio 6
    except TypeError:
        demo.launch(**kw)                # Gradio 5 (no css argument in launch)


if __name__ == "__main__":
    main()
