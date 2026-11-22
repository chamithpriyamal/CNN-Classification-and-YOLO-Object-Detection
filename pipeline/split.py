"""Step 3: session-based, stratified 70/15/15 split -> YOLO Dataset/ + data.yaml + CNN Classification/.

Whole sessions (member + session, e.g. m2_s04) go to ONE split, so near-identical photos never
leak between train/val/test. Among many random session assignments (fixed seed) it keeps the one
whose pos/neg counts are closest to 70/15/15 in every split.

  py split.py                 TEMPORARY split for testing code -> Dataset_TEMP/, Classification_TEMP/,
                              split_list_TEMP.csv  (will change when more images arrive)
  py split.py --final         FINAL split -> Dataset/, Classification/, split_list_FINAL.csv.
                              Refuses to run again once split_list_FINAL.csv exists (frozen).
  py split.py --final --rebuild
                              Rebuild Dataset/ and Classification/ from the frozen split_list_FINAL.csv
                              (e.g. on another computer) without re-splitting.
Options: --seed 42  --trials 20000  --yaml-path "C:/path/to/Dataset"
"""
import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from common import HERE, read_csv, write_csv

C = HERE / "combined"
SPLITS = ("train", "val", "test")
RATIO = {"train": 0.70, "val": 0.15, "test": 0.15}
CNN_DIR = {"pos": "Target_Present", "neg": "Target_Absent"}  # Keras alphabetical: Absent=0, Present=1


def choose_split(rows, seed, trials):
    groups = {}
    for r in rows:
        g = groups.setdefault(r["group"], Counter())
        g[r["cls"]] += 1
    names = sorted(groups)
    tot = Counter(r["cls"] for r in rows)
    target = {s: {c: RATIO[s] * tot[c] for c in ("pos", "neg")} for s in SPLITS}
    rng = random.Random(seed)
    best, best_cost = None, float("inf")
    for _ in range(trials):
        order = names[:]
        rng.shuffle(order)
        assign, cnt = {}, {s: Counter() for s in SPLITS}
        for g in order:  # greedy: put each session where it reduces the remaining deficit most
            def gain(s):
                return sum(max(0.0, target[s][c] - cnt[s][c]) - max(0.0, target[s][c] - cnt[s][c] - groups[g][c])
                           for c in ("pos", "neg")) + rng.random() * 0.5
            s = max(SPLITS, key=gain)
            assign[g] = s
            cnt[s] += groups[g]
        cost = sum((cnt[s][c] - target[s][c]) ** 2 for s in SPLITS for c in ("pos", "neg"))
        # val/test should not come from a single member only
        for s in ("val", "test"):
            if len({g.split("_")[0] for g, v in assign.items() if v == s}) < 2:
                cost += 50
        if cost < best_cost:
            best, best_cost = assign, cost
    return best


def build(rows, split_of, tag, yaml_path, final):
    ds = HERE / f"Dataset{tag}"
    cl = HERE / f"Classification{tag}"
    for d in (ds, cl):
        if d.exists():
            shutil.rmtree(d)
    for s in SPLITS:
        for k in ("images", "labels"):
            (ds / k / s).mkdir(parents=True)
        for c in CNN_DIR.values():
            (cl / s / c).mkdir(parents=True)
    for r in rows:
        s, n = split_of[r["new_name"]], r["new_name"]
        shutil.copy2(C / "images" / f"{n}.jpg", ds / "images" / s / f"{n}.jpg")
        shutil.copy2(C / "labels" / f"{n}.txt", ds / "labels" / s / f"{n}.txt")
        shutil.copy2(C / "images" / f"{n}.jpg", cl / s / CNN_DIR[r["cls"]] / f"{n}.jpg")
    path = yaml_path or ds.resolve().as_posix()
    note = "FINAL frozen split" if final else "TEMPORARY split for testing code only - it WILL change"
    (ds / "data.yaml").write_text(
        f"# Cat-mug dataset - {note}\n"
        f"# If you moved this folder, change 'path' to where the Dataset folder is now.\n"
        f"path: {path}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: cat_mug\n", encoding="utf-8")
    if not final:
        for d in (ds, cl):
            (d / "TEMPORARY_SPLIT_README.txt").write_text(
                "TEMPORARY split, made before all members' images were in.\n"
                "Use it only to test that your code runs. Do not report results from it.\n"
                "The final frozen split will replace it.\n", encoding="utf-8")
    return ds, cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="with --final: rebuild folders from split_list_FINAL.csv")
    ap.add_argument("--force", action="store_true", help="overwrite a frozen final split (only if the whole group agrees)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=20000)
    ap.add_argument("--yaml-path", default=None, help="text to write as 'path:' in data.yaml")
    a = ap.parse_args()

    rows = read_csv(C / "manifest.csv")
    if not rows:
        sys.exit("No combined/manifest.csv - run combine.py and check.py first.")
    if any(r["session"] == "0" for r in rows):
        sys.exit("Some images have no session (s00). Fill sessions.csv, then run combine.py again.")
    tag = "" if a.final else "_TEMP"
    list_path = HERE / f"split_list{'_FINAL' if a.final else '_TEMP'}.csv"

    if a.final and a.rebuild:
        split_of = {r["new_name"]: r["split"] for r in read_csv(list_path)}
        missing = [r["new_name"] for r in rows if r["new_name"] not in split_of]
        if not split_of or missing:
            sys.exit(f"split_list_FINAL.csv is missing or does not match combined/ ({len(missing)} images missing).")
        rows = [r for r in rows if r["new_name"] in split_of]
    else:
        if a.final and list_path.exists() and not a.force:
            sys.exit("split_list_FINAL.csv already exists: the final split is FROZEN.\n"
                     "Use --final --rebuild to recreate the folders from it.")
        assign = choose_split(rows, a.seed, a.trials)
        split_of = {r["new_name"]: assign[r["group"]] for r in rows}
        out = [dict(file=f"{r['new_name']}.jpg", new_name=r["new_name"], split=split_of[r["new_name"]],
                    cls=r["cls"], cnn_label=CNN_DIR[r["cls"]], session_group=r["group"],
                    member=r["member"], original_name=r["original_name"]) for r in rows]
        out.sort(key=lambda d: (SPLITS.index(d["split"]), d["new_name"]))
        write_csv(list_path, out, list(out[0].keys()))

    ds, cl = build(rows, split_of, tag, a.yaml_path, a.final)

    lines = [f"{'FINAL' if a.final else 'TEMPORARY'} split  (seed {a.seed}, {len(rows)} images)", "",
             f"{'split':6} {'pos':>4} {'neg':>4} {'total':>6} {'%':>6}  sessions"]
    for s in SPLITS:
        rs = [r for r in rows if split_of[r["new_name"]] == s]
        p = sum(r["cls"] == "pos" for r in rs)
        gs = sorted({r["group"] for r in rs})
        lines.append(f"{s:6} {p:4} {len(rs)-p:4} {len(rs):6} {100*len(rs)/len(rows):5.1f}%  {', '.join(gs)}")
    summary = "\n".join(lines)
    (ds / "split_summary.txt").write_text(summary + "\n", encoding="utf-8")
    shutil.copy2(list_path, ds / list_path.name)
    print(summary)
    print(f"\nWrote {list_path.name}, {ds.name}/ (with data.yaml), {cl.name}/")


if __name__ == "__main__":
    main()
