# Cat-mug dataset pipeline (Member 1)

Combines every member's zip into one consistently named dataset, checks it, and makes the
session-based 70/15/15 split for YOLO (`Dataset/` + `data.yaml`) and the CNN (`Classification/`).
Original zips are never modified.

## Setup (Windows)
Put this `pipeline` folder next to the member zips, then in a terminal opened in `pipeline`:
```
py -m pip install pillow numpy
```

## Files you edit
| File | What it holds |
|---|---|
| `members.csv` | member id, name, zip (or folder with `pos/` and `neg/`). Umesha's row is commented out with `#`. |
| `sessions.csv` | session (scene) number for every original image. **Each member: check your own rows.** |
| `label_fixes.csv` | agreed label corrections (now: remove the mirror-reflection box in Shahana's M2_pos_012). |

Member ids: **m1 Chamith, m2 Amit, m3 Shahana, m4 Umesha.** (The old zip prefixes differ; `combined/manifest.csv` maps new names to originals.)

## Run
```
py combine.py      # -> combined/images, combined/labels, combined/manifest.csv
py check.py        # -> combined/check_report.txt, combined/contact_sheets/  (exit 1 on errors)
py split.py        # -> TEMPORARY split: Dataset_TEMP/, Classification_TEMP/, split_list_TEMP.csv
```
New file names: `m2_s04_pos_012.jpg` = member 2, session 4, positive, number 12 (labels have the same name with `.txt`; negatives have an empty `.txt`).

## Adding Umesha's images
1. Put `umesha_clean.zip` (folders `pos/` and `neg/`, YOLO .txt next to each positive) next to the other zips.
2. Remove the `#` in front of the m4 line in `members.csv`.
3. Add `m4,<original file name without extension>,<session>` rows to `sessions.csv` (combine.py lists any image it can't find a session for).
4. Run `py combine.py` and `py check.py`, fix anything reported.

## Final split (only once ALL images are in)
```
py split.py --final
```
Writes `Dataset/`, `Classification/` and `split_list_FINAL.csv`. After that the split is **frozen**: running it again is refused.
To recreate the folders from the frozen list on another computer: `py split.py --final --rebuild`.

## Notes
- A "session" here is a scene (same place, same time). All images of a session go to the same split, so near-identical photos don't leak into val/test.
- `split.py` tries 20,000 session assignments (seed 42) and keeps the one closest to 70/15/15 for positives and negatives separately, with val and test each drawing on at least two members.
- `data.yaml` gets the absolute path of `Dataset/` on the computer where you run `split.py`. If you move the folder, edit `path:`.
- CNN labels: Keras sorts folders alphabetically, so `Target_Absent = 0`, `Target_Present = 1`.
