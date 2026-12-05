# Cat-Mug Detector: demo app

A Gradio web app for the presentation. It runs on your own laptop and opens in the browser.
The tabs follow the presentation order:

| Tab | What it shows |
|---|---|
| **1 · Dataset** (M1) | Train/val/test split table (154/33/33, positives and negatives), images per member, sample photos with their ground-truth boxes, the box-check figure and `data.yaml`. |
| **2 · Results** (M2, M3) | One sub-tab per part: **CNN baseline** (settings, val metrics, curves, confusion matrix, errors), **CNN optimization** (round 1 opt_A–opt_D and round 2 extra runs, curves, test confusion matrices and errors; final CNN = D_bs8), **YOLO** (3 runs, test P/R/mAP, curves, PR curve, confusion matrix, good and bad detections), **CNN vs YOLO** (test table: YOLO 0.909, final CNN 0.848, opt_D 0.909). |
| **3 · Try it** | Upload a photo or click a test example. The CNN's answer and probability sit next to YOLO's boxes. The examples include the hard cases (face turned away, far away, clutter, navy laptop, mortar bowl). |
| **4 · Live webcam** | Live YOLO boxes on the laptop camera (the finale). |

Models: **CNN = D_bs8** (`notebooks/cnn_optimized_extra.ipynb`) in `models/cnn.keras`, **YOLO = yolo11n run A_640** (`notebooks/yolo11n.ipynb`) in `models/yolo_best.pt`. Both files are git-ignored, so copy them in by hand on a new computer.

All numbers and plots are read from files already in the repo (`notebooks/outputs/`, `pipeline/split_list_FINAL.csv`, `frontend/assets/`). Nothing is retrained.

## Folder layout

```
frontend/
  app.py                  the app
  config.yaml             all settings (model paths, result folders, threshold, port)
  prepare_demo_assets.py  rebuilds examples/ and assets/ from the repo (only needed if they are missing)
  requirements.txt
  models/                 cnn.keras (D_bs8) and yolo_best.pt (A_640), not in git
  examples/               9 test photos + examples.csv (the note shown for each one)
  assets/                 dataset photo grid, opt_D plots taken from cnn_optimized.ipynb, D_bs8 error grid
  results/                optional: extra PNGs dropped here show up under Results > Other files
```

## Run it on Windows

You only need to do steps 1 to 3 once. Use **Python 3.11, 3.12 or 3.13 (64-bit)** from python.org.

1. Open **PowerShell** in the `frontend` folder (Shift + right-click in the folder, then *Open PowerShell window here*, or `cd` to it).
2. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell says scripts are disabled, run this once and try again:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
   (In the old Command Prompt use `.venv\Scripts\activate.bat` instead.)
3. Install the packages (takes a few minutes, TensorFlow and PyTorch are big):
   ```powershell
   pip install -r requirements.txt
   ```
4. Start the app:
   ```powershell
   python app.py
   ```
   The first start takes about 30 seconds (TensorFlow and PyTorch load). The two lines under
   *Model status* must both be green.
   The browser opens at <http://127.0.0.1:7860>. Stop it with **Ctrl + C** in PowerShell.

Next time, just run `.\.venv\Scripts\Activate.ps1` and `python app.py`.

To show it on another device for a moment, run `python app.py --share`. It prints a temporary public `gradio.live` link.

## Presentation checklist

1. Start the app 5 minutes before (`.\.venv\Scripts\Activate.ps1`, then `python app.py`).
2. Open *Model status* and check both lines are green.
3. Click through: **1 · Dataset** → **2 · Results** (baseline → optimization → YOLO → CNN vs YOLO) → **3 · Try it** (click an easy example, then the navy laptop and the mug with the face turned away) → **4 · Live webcam** with the real mug.
4. Have the real cat mug and a dark non-mug object (a black cup, a laptop) ready for the webcam.

## Changing models or files

- Other model files: change `model_path` in `config.yaml`. Windows paths work with forward slashes, e.g. `C:/Users/you/project/best.pt`.
- Result folders: the `paths:` block in `config.yaml` points to `../notebooks/outputs`, `../pipeline/split_list_FINAL.csv` and `assets/`.
- If `examples/` or `assets/` are missing, run `python prepare_demo_assets.py` in the `frontend` folder. It needs `mug_dataset_FINAL.zip` in the repo root.
- CNN settings in `config.yaml`: `image_size` must match training (`[224, 224]`); `rescale: auto` detects the `Rescaling(1/255)` layer; `threshold: 0.5`; labels `Target_Absent = 0`, `Target_Present = 1`.

### Why the app removes the augmentation layers from the CNN

The optimized CNNs have the augmentation layers (RandomFlip, RandomRotation, RandomZoom, ...) inside the model. The `.keras` file saves them with `training=True`. Keras 3.13 (used in Colab) ignores that at prediction time, but newer Keras (3.15+, which `pip install` gives you now) keeps augmenting, so the same photo gets a different answer every time. The app rebuilds the CNN without those layers when it loads. With that, it gives the same results as the notebook (test accuracy 0.848, the same 5 errors). The *Model status* line says how many layers it switched off.

## Troubleshooting

- **App closes with `LLVM ERROR: ... registered more than once`:** this is a clash between PyTorch and TensorFlow. `app.py` already loads PyTorch first to avoid it. If you edit the code, keep `import torch` above any TensorFlow/Keras import.
- **CNN answer changes when you click the same photo again:** the augmentation layers are still active. Check the *Model status* line says "7 augmentation layers switched off".
- **Webcam tab shows nothing:** allow camera access in the browser and press the record button on the camera box. Use Chrome or Edge.
- **Webcam is slow:** lower `yolo.image_size` in `config.yaml` (for example to `320`).
- **Port 7860 is busy:** change `app.port` in `config.yaml`.
