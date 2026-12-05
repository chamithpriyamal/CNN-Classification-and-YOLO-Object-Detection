"""Build the small demo files the app shows (run once, from the frontend folder).

    python prepare_demo_assets.py

It only reads files that are already in the repo and writes:

  examples/*.jpg + examples/examples.csv   hard test photos for the Predict tab (one click each)
  assets/dataset_samples/*.jpg             photo grid for the Dataset tab (green = ground-truth box)
  assets/cnn_opt/*                         plots and the experiment table saved inside
                                           notebooks/cnn_optimized.ipynb (opt_A..opt_D)
  assets/cnn_final/test_errors_D_bs8.jpg   the 5 test images the final CNN (D_bs8) got wrong

Sources: ../mug_dataset_FINAL.zip, ../notebooks/*.ipynb. Nothing is retrained.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ZIP = REPO / "mug_dataset_FINAL.zip"
NB_OPT = REPO / "notebooks" / "cnn_optimized.ipynb"
NB_EXTRA = REPO / "notebooks" / "cnn_optimized_extra.ipynb"
ASSETS = HERE / "assets"
EXAMPLES = HERE / "examples"

# Hard test images for the Predict tab. The "test run" numbers come from the notebooks
# (cnn_optimized_extra.ipynb for the CNN D_bs8, outputs/yolo/test_per_image.csv for YOLO).
EXAMPLE_LIST = [
    ("m2_s05_pos_027.jpg", "Easy: the cat mug in plain view. Both models get it right."),
    ("m2_s05_neg_016.jpg", "Easy negative: no mug. Both models get it right."),
    ("m1_s06_pos_023.jpg", "Hard: the cat face is turned away. Test run: CNN missed it (p=0.29), YOLO found it."),
    ("m3_s05_pos_008.jpg", "Hard: cluttered fridge door. Test run: CNN missed it (p=0.45), YOLO found it."),
    ("m3_s08_pos_012.jpg", "Hard: small mug far away on the floor. Test run: CNN missed it (p=0.40), YOLO found it."),
    ("m3_s16_pos_023.jpg", "Hard: mug sideways against wall tiles. Test run: both right, but the YOLO box is loose (IoU 0.74)."),
    ("m4_s02_neg_004.jpg", "False alarm: navy laptop, no mug. Test run: both models said 'mug' (CNN p=0.79, YOLO 0.81)."),
    ("m1_s08_neg_023.jpg", "False alarm: black speckled mortar bowl. Test run: YOLO drew a weak box (0.43). The CNN is right on the line (p about 0.50), so it can tip either way."),
    ("m4_s02_neg_003.jpg", "False alarm: silver laptop. Test run: YOLO drew a weak box (0.40), CNN was right."),
]


def zip_index(z: zipfile.ZipFile) -> dict[str, str]:
    """Map 'images/test/x.jpg' style keys to the real names (the zip uses backslashes)."""
    out = {}
    for n in z.namelist():
        key = n.replace("\\", "/")
        if key.startswith("Dataset/"):
            key = key[len("Dataset/"):]
        out[key] = n
    return out


def find_split(idx: dict[str, str], fname: str) -> str:
    for split in ("train", "val", "test"):
        if f"images/{split}/{fname}" in idx:
            return split
    raise FileNotFoundError(fname)


def read_boxes(z, idx, split, fname):
    key = f"labels/{split}/{Path(fname).stem}.txt"
    if key not in idx:
        return []
    rows = []
    for line in z.read(idx[key]).decode().split("\n"):
        p = line.split()
        if len(p) == 5:
            rows.append([float(v) for v in p[1:]])
    return rows


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_gt(img: Image.Image, boxes) -> Image.Image:
    d = ImageDraw.Draw(img)
    w, h = img.size
    lw = max(3, round(min(w, h) / 120))
    for cx, cy, bw, bh in boxes:
        d.rectangle([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                    outline=(0, 200, 83), width=lw)
    return img


def examples(z, idx):
    EXAMPLES.mkdir(exist_ok=True)
    with open(EXAMPLES / "examples.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "truth", "note"])
        for fname, note in EXAMPLE_LIST:
            data = z.read(idx[f"images/test/{fname}"])
            (EXAMPLES / fname).write_bytes(data)
            wr.writerow([fname, "Target_Present" if "_pos_" in fname else "Target_Absent", note])
    print(f"examples: {len(EXAMPLE_LIST)} photos -> {EXAMPLES}")


def dataset_samples(z, idx):
    out = ASSETS / "dataset_samples"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):
        old.unlink()
    train = sorted(k.split("/")[-1] for k in idx if k.startswith("images/train/") and k.endswith(".jpg"))
    picked = []
    for m in ("m1", "m2", "m3", "m4"):
        pos = [f for f in train if f.startswith(m) and "_pos_" in f]
        neg = [f for f in train if f.startswith(m) and "_neg_" in f]
        # two positives from different sessions + one negative per member
        sessions, chosen = set(), []
        for f in pos[:: max(1, len(pos) // 6)]:
            s = f[:6]
            if s not in sessions:
                sessions.add(s)
                chosen.append(f)
            if len(chosen) == 2:
                break
        picked += chosen + neg[len(neg) // 2: len(neg) // 2 + 1]
    for fname in picked:
        img = Image.open(io.BytesIO(z.read(idx[f"images/train/{fname}"]))).convert("RGB")
        img.thumbnail((640, 640))
        draw_gt(img, read_boxes(z, idx, "train", fname))
        img.save(out / fname, quality=88)
    print(f"dataset samples: {len(picked)} photos -> {out}")


def notebook_pngs(nb_path: Path, cell_to_name: dict[int, list[str]], out: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(nb["cells"]):
        names = list(cell_to_name.get(i, []))
        for o in c.get("outputs", []):
            d = o.get("data", {})
            if "image/png" in d and names:
                (out / names.pop(0)).write_bytes(base64.b64decode(d["image/png"]))
    return nb


class _Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self._row, self._cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = ""

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._row is not None:
            self._row.append((self._cell or "").strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell += data


def opt_table(nb) -> list[list[str]]:
    """The opt_A..opt_D validation table that cnn_optimized.ipynb displays (it is not saved as a CSV)."""
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            html = "".join(o.get("data", {}).get("text/html", []))
            if "opt_D" in html and "val_acc" in html:
                p = _Table()
                p.feed(html)
                header = ["run"] + p.rows[0][1:]
                body = [r for r in p.rows[1:] if r and r[0] and any(r[1:])]
                return [header] + body
    return []


def error_grid(z, idx, nb_extra, out_file: Path):
    """Grid of the test images the final CNN got wrong (list printed in cnn_optimized_extra.ipynb)."""
    text = ""
    for c in nb_extra["cells"]:
        for o in c.get("outputs", []):
            text += "".join(o.get("text", []))
    errs = re.findall(r"(FP|FN)\s+p\(present\)=([0-9.]+)\s+(\S+\.jpg)", text)
    if not errs:
        print("no D_bs8 error list found in the notebook")
        return
    tile = 300
    grid = Image.new("RGB", (tile * len(errs), tile + 46), "white")
    d = ImageDraw.Draw(grid)
    f = font(18)
    for i, (kind, p, fname) in enumerate(errs):
        img = Image.open(io.BytesIO(z.read(idx[f"images/test/{fname}"]))).convert("RGB")
        img.thumbnail((tile, tile))
        grid.paste(img, (i * tile + (tile - img.width) // 2, (tile - img.height) // 2))
        label = f"{kind}  p(present)={p}"
        d.text((i * tile + 8, tile + 4), label, fill=(200, 0, 0), font=f)
        d.text((i * tile + 8, tile + 24), fname, fill=(60, 60, 60), font=font(14))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_file, quality=90)
    print(f"D_bs8 test errors: {len(errs)} -> {out_file}")


def main():
    z = zipfile.ZipFile(ZIP)
    idx = zip_index(z)
    examples(z, idx)
    dataset_samples(z, idx)

    nb_opt = notebook_pngs(NB_OPT, {10: ["opt_curves.png"], 14: ["opt_D_test_confusion_matrix.png"],
                                    18: ["opt_D_test_errors.png"]}, ASSETS / "cnn_opt")
    rows = opt_table(nb_opt)
    if rows:
        with open(ASSETS / "cnn_opt" / "experiments_val.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
    print(f"cnn_opt: plots + experiments_val.csv ({len(rows) - 1} runs) -> {ASSETS / 'cnn_opt'}")

    nb_extra = json.loads(NB_EXTRA.read_text(encoding="utf-8"))
    error_grid(z, idx, nb_extra, ASSETS / "cnn_final" / "test_errors_D_bs8.jpg")


if __name__ == "__main__":
    main()
