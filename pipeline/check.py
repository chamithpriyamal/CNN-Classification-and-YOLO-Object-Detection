"""Step 2: check the combined dataset before splitting.

Checks: every image has a label, positives have >=1 box, negatives have an EMPTY label,
class id is 0, coordinates are normalized and inside the image, images open and have no
EXIF rotation left, exact duplicates (md5), near-duplicates (difference hash), and images
without a session. Also draws contact sheets with the boxes so you can eyeball them.

Writes: combined/check_report.txt and combined/contact_sheets/<member>.jpg
Usage:  py check.py   [--near-dup 6]   (smaller = stricter; 0-64 bits differ out of 64)
Exit code 1 if any ERROR was found.
"""
import argparse
import itertools
import sys
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from common import HERE, read_csv, parse_label

C = HERE / "combined"


def dhash(path, size=8):
    a = np.asarray(Image.open(path).convert("L").resize((size + 1, size)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def contact_sheet(rows, out, cols=10, tw=150, th=200):
    sheet = Image.new("RGB", (cols * tw, ((len(rows) + cols - 1) // cols) * (th + 16)), "white")
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        im = Image.open(C / "images" / f"{r['new_name']}.jpg").convert("RGB")
        W, H = im.size
        dr = ImageDraw.Draw(im)
        for _, x, y, w, h in parse_label((C / "labels" / f"{r['new_name']}.txt").read_text()):
            dr.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H],
                         outline="red", width=max(3, W // 150))
        im.thumbnail((tw, th))
        x0, y0 = (i % cols) * tw, (i // cols) * (th + 16)
        sheet.paste(im, (x0, y0))
        d.text((x0 + 2, y0 + th + 2), r["new_name"], fill="black")
    sheet.save(out, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--near-dup", type=int, default=6, help="max differing hash bits to call a near-duplicate")
    args = ap.parse_args()

    rows = read_csv(C / "manifest.csv")
    if not rows:
        sys.exit("No combined/manifest.csv - run combine.py first.")
    errors, warns, info = [], [], []

    for r in rows:
        n, img, lab = r["new_name"], C / "images" / f"{r['new_name']}.jpg", C / "labels" / f"{r['new_name']}.txt"
        if not img.exists():
            errors.append(f"{n}: image missing"); continue
        if not lab.exists():
            errors.append(f"{n}: label .txt missing"); continue
        try:
            im = Image.open(img); im.verify()
            im = Image.open(img)
            if im.getexif().get(274, 1) != 1:
                warns.append(f"{n}: EXIF orientation tag {im.getexif().get(274)} - boxes may not match")
        except Exception as e:
            errors.append(f"{n}: image cannot be opened ({e})"); continue
        try:
            boxes = parse_label(lab.read_text(encoding="utf-8"))
        except ValueError as e:
            errors.append(f"{n}: bad label {e}"); continue
        if r["cls"] == "pos" and not boxes:
            errors.append(f"{n}: positive image with no box")
        if r["cls"] == "neg" and boxes:
            errors.append(f"{n}: negative image must have an EMPTY label but has {len(boxes)} box(es)")
        for c, x, y, w, h in boxes:
            if c != "0":
                errors.append(f"{n}: class id {c} (must be 0)")
            if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                errors.append(f"{n}: box values not normalized 0-1: {x} {y} {w} {h}")
            elif x - w / 2 < -0.01 or x + w / 2 > 1.01 or y - h / 2 < -0.01 or y + h / 2 > 1.01:
                warns.append(f"{n}: box sticks out of the image")
            elif w * h < 0.0005:
                warns.append(f"{n}: very small box ({w:.3f} x {h:.3f}) - check it")
        if len(boxes) > 1:
            info.append(f"{n}: {len(boxes)} boxes")
        if r["session"] == "0":
            warns.append(f"{n}: no session assigned (s00) - add it to sessions.csv")

    md5 = Counter(r["md5"] for r in rows)
    for h, k in md5.items():
        if k > 1:
            errors.append("exact duplicate files: " + ", ".join(r["new_name"] for r in rows if r["md5"] == h))

    hashes = {r["new_name"]: dhash(C / "images" / f"{r['new_name']}.jpg") for r in rows}
    group = {r["new_name"]: r["group"] for r in rows}
    near = []
    for a, b in itertools.combinations(hashes, 2):
        d = int((hashes[a] != hashes[b]).sum())
        if d <= args.near_dup:
            near.append((d, a, b))
    for d, a, b in sorted(near):
        msg = f"near-duplicate ({d} bits): {a} ~ {b}"
        if group[a] != group[b]:
            warns.append(msg + "  <- DIFFERENT sessions: could leak across splits, put them in one session")
        else:
            info.append(msg + "  (same session, OK)")

    (C / "contact_sheets").mkdir(exist_ok=True)
    for mid in sorted({r["member_id"] for r in rows}):
        mr = sorted((r for r in rows if r["member_id"] == mid), key=lambda r: (r["session"].zfill(3), r["cls"], r["new_name"]))
        contact_sheet(mr, C / "contact_sheets" / f"{mid}.jpg")

    lines = ["CAT-MUG DATASET CHECK", "=" * 60]
    pos = sum(r["cls"] == "pos" for r in rows)
    lines.append(f"Images: {len(rows)}  (pos {pos}, neg {len(rows) - pos})   boxes: {sum(max(0, int(r['n_boxes'])) for r in rows)}")
    lines.append(f"Sessions (member_session groups): {len({r['group'] for r in rows})}")
    lines.append("\nPer member / session (pos/neg):")
    for mid in sorted({r["member_id"] for r in rows}):
        mr = [r for r in rows if r["member_id"] == mid]
        gs = sorted({r["group"] for r in mr})
        parts = [f"{g[-3:]} {sum(r['cls']=='pos' for r in mr if r['group']==g)}/{sum(r['cls']=='neg' for r in mr if r['group']==g)}" for g in gs]
        lines.append(f"  {mid} {mr[0]['member']}: {sum(r['cls']=='pos' for r in mr)} pos, {sum(r['cls']=='neg' for r in mr)} neg | " + ", ".join(parts))
    if len(rows) < 200:
        warns.append(f"only {len(rows)} images; the project needs at least 200")
    for title, items in (("ERRORS", errors), ("WARNINGS", warns), ("INFO", info)):
        lines.append(f"\n{title} ({len(items)}):")
        lines += [f"  - {x}" for x in items] or ["  none"]
    lines.append(f"\nContact sheets: {C / 'contact_sheets'}")
    report = "\n".join(lines)
    (C / "check_report.txt").write_text(report, encoding="utf-8")
    print(report)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
