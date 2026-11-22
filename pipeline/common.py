"""Shared helpers for the cat-mug dataset pipeline (Pillow + numpy only, runs on Windows/macOS/Linux)."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_csv(path):
    """Read a CSV into a list of dicts, skipping blank lines and lines starting with '#'."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith("#")]
    return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(lines)]


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def parse_label(text):
    """Return list of (cls, x, y, w, h) tuples; raises ValueError on a malformed line."""
    boxes = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"line {i}: expected 5 values, got {len(parts)}")
        boxes.append((parts[0],) + tuple(float(v) for v in parts[1:]))
    return boxes
