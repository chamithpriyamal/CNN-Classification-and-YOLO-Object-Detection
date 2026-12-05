# Cat-mug dataset pipeline

This folder records the pipeline and frozen 220-image dataset split used for the submitted CNN optimization run. Images and labels are not stored in Git.

## Frozen dataset snapshot

- 220 images: 114 positive and 106 negative
- Four contributors, with source archives listed in `members.csv`
- Train: 154 (80 positive, 74 negative)
- Validation: 33 (17 positive, 16 negative)
- Test: 33 (17 positive, 16 negative)
- Split assignments: `split_list_FINAL.csv`
- Image metadata and checksums: `combined/manifest.csv`
- Recorded dataset check: `combined/check_report.txt` (0 errors, 0 warnings)

Every photo session is assigned to one split. The frozen split list is the authority; do not make a new final split for these results.

## Rebuild the dataset folders

The original source archives are not in Git. Place the exact archives named in `members.csv` at the paths listed there, relative to this `pipeline` folder. Then run from this directory:

```powershell
py -m pip install pillow numpy
py combine.py
py check.py
py split.py --final --rebuild
```

This recreates `combined/images/`, `combined/labels/`, `Dataset/` and `Classification/` from the source archives and frozen split list. The generated images and folders are ignored by Git. If a source archive is missing or has changed, the frozen split may not match; do not use `--final --force` to make a replacement split without team agreement.

`Dataset/data.yaml` contains a local path. If you move the generated folder, update its `path:` value before training YOLO.

## Labels and classes

- YOLO class `0` is `cat_mug`; negative images have empty label files.
- CNN classes sort alphabetically: `Target_Absent = 0`, `Target_Present = 1`.
- `sessions.csv` maps original filenames to photo sessions.
- `label_fixes.csv` records the agreed correction for a reflected mug annotation.
