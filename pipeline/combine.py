"""Step 1: combine every member's dataset into combined/ with consistent names.

Reads:
  members.csv      member_id,name,source  (source = zip file or folder with pos/ and neg/ subfolders)
  sessions.csv     member_id,original_stem,session   (photo session / scene number per image)
  label_fixes.csv  member_id,original_stem,action,line,note   (agreed label corrections)
Writes (combined/ is rebuilt from scratch every run; source zips are never changed):
  combined/images/m1_s03_pos_007.jpg
  combined/labels/m1_s03_pos_007.txt   (empty file for negatives)
  combined/manifest.csv                (new name <-> original name, member, session, boxes, size, md5)

Usage:  py combine.py                    (Windows)   |   python3 combine.py
        py combine.py --max-side 1280    also shrink images whose longest side is over 1280 px
                                         (labels are normalized, so they stay correct)
"""
import argparse
import hashlib
import io
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

from common import HERE, IMG_EXTS, read_csv, write_csv, parse_label

OUT = HERE / "combined"


def iter_source(src: Path):
    """Yield (cls, stem, ext, image_bytes, label_text_or_None) from a zip or folder."""
    files = {}
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                name = info.filename.replace("\\", "/")  # Windows-made zips use backslashes
                if info.is_dir() or "__MACOSX" in name or Path(name).name.startswith("."):
                    continue
                files[name] = z.read(info)
    elif src.is_dir():
        for p in src.rglob("*"):
            if p.is_file() and not p.name.startswith("."):
                files[p.relative_to(src).as_posix()] = p.read_bytes()
    else:
        sys.exit(f"ERROR: source not found: {src}")

    by_dir = {}
    for name, data in files.items():
        parts = name.lower().split("/")
        cls = "pos" if "pos" in parts[:-1] else "neg" if "neg" in parts[:-1] else None
        if cls is None:
            continue
        p = Path(name)
        by_dir.setdefault((cls, p.stem), {})[p.suffix.lower()] = data
    for (cls, stem), d in sorted(by_dir.items()):
        img_ext = next((e for e in d if e in IMG_EXTS), None)
        if img_ext is None:
            print(f"  WARNING: label without image skipped: {cls}/{stem}")
            continue
        lab = d.get(".txt")
        yield cls, stem, img_ext, d[img_ext], (lab.decode("utf-8-sig") if lab is not None else None)


def to_jpg_bytes(data, ext, max_side=0):
    """Keep JPEG bytes as they are (no quality loss) unless the image needs rotating, converting or shrinking."""
    im = Image.open(io.BytesIO(data))
    im.load()
    orient = im.getexif().get(274, 1)
    too_big = max_side and max(im.size) > max_side
    if ext in (".jpg", ".jpeg") and orient == 1 and not too_big:
        return data, im.size
    im = ImageOps.exif_transpose(im).convert("RGB")  # bake rotation in so boxes match pixels
    if too_big:
        im.thumbnail((max_side, max_side), Image.LANCZOS)  # keeps aspect ratio
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return buf.getvalue(), im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-side", type=int, default=0, help="shrink images larger than this (px, longest side); 0 = keep size")
    args = ap.parse_args()
    members = read_csv(HERE / "members.csv")
    sessions = {(r["member_id"], r["original_stem"]): int(r["session"]) for r in read_csv(HERE / "sessions.csv")}
    fixes = {}
    for r in read_csv(HERE / "label_fixes.csv"):
        fixes.setdefault((r["member_id"], r["original_stem"]), []).append(r)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "images").mkdir(parents=True)
    (OUT / "labels").mkdir()

    rows, missing_session, used_fixes = [], [], set()
    for m in members:
        mid, src = m["member_id"], (HERE / m["source"]).resolve()
        print(f"{mid} ({m['name']}): {src.name}")
        items = list(iter_source(src))
        counters = {}
        # stable order: class, session, original name
        items.sort(key=lambda t: (t[0], sessions.get((mid, t[1]), 0), t[1]))
        for cls, stem, ext, data, label in items:
            sess = sessions.get((mid, stem))
            if sess is None:
                missing_session.append(f"{mid},{stem}")
                sess = 0
            key = (cls,)
            counters[key] = counters.get(key, 0) + 1
            new = f"{mid}_s{sess:02d}_{cls}_{counters[key]:03d}"

            if label is None:
                if cls == "neg":
                    label = ""  # negatives get an empty label file
                else:
                    print(f"  ERROR: positive without label: {stem} (kept, check.py will flag it)")
                    label = ""
            lines = label.splitlines()
            for fx in fixes.get((mid, stem), []):
                if fx["action"] == "remove_line":
                    n = int(fx["line"])
                    if 1 <= n <= len(lines):
                        print(f"  fix: {stem} removed label line {n} ({fx.get('note', '')})")
                        lines[n - 1] = None
                        used_fixes.add((mid, stem))
            lines = [l for l in lines if l is not None and l.strip()]
            label = "\n".join(lines) + ("\n" if lines else "")

            jpg, (w, h) = to_jpg_bytes(data, ext, args.max_side)
            (OUT / "images" / f"{new}.jpg").write_bytes(jpg)
            (OUT / "labels" / f"{new}.txt").write_text(label, encoding="utf-8")
            try:
                n_boxes = len(parse_label(label))
            except ValueError:
                n_boxes = -1
            rows.append(dict(new_name=new, member_id=mid, member=m["name"], session=sess,
                             group=f"{mid}_s{sess:02d}", cls=cls, n_boxes=n_boxes, width=w, height=h,
                             source=src.name, original_name=f"{cls}/{stem}{ext}",
                             md5=hashlib.md5(jpg).hexdigest()))
        print(f"  {sum(1 for r in rows if r['member_id']==mid and r['cls']=='pos')} pos, "
              f"{sum(1 for r in rows if r['member_id']==mid and r['cls']=='neg')} neg")

    write_csv(OUT / "manifest.csv", rows, list(rows[0].keys()))
    for k in fixes.keys() - used_fixes:
        print(f"WARNING: label fix not applied (image or line not found): {k}")
    if missing_session:
        print(f"\nWARNING: {len(missing_session)} images have no session in sessions.csv -> named s00."
              " Add them to sessions.csv and run again:")
        print("\n".join("  " + s for s in missing_session[:50]))
    pos = sum(r["cls"] == "pos" for r in rows)
    print(f"\nTotal: {len(rows)} images ({pos} pos, {len(rows)-pos} neg) -> {OUT}")


if __name__ == "__main__":
    main()
