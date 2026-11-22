# Cat-Mug Detector: demo app (draft)

A small Gradio web app for the presentation. It runs on your own laptop and opens in the browser.

| Tab | What it shows |
|---|---|
| **Predict** | Upload a photo. The CNN says *Target Present* or *Target Absent* with its confidence, and YOLO draws boxes around the cat mug. A slider sets the YOLO confidence threshold. |
| **Webcam** | Live YOLO boxes on the laptop camera. |
| **Results** | Training curves, the CNN vs YOLO table and any plots (confusion matrices, PR curves) from the `results/` folder. |

> **Draft:** no real models are included. Add the final ones as described below.

## Folder layout

```
frontend/
  app.py              the app
  config.yaml         all settings (model paths, image size, threshold, port)
  requirements.txt
  models/             put cnn.keras and yolo_best.pt here
  results/            put metrics.csv, cnn_history.csv, yolo_results.csv and PNG plots here
  examples/           optional demo photos (shown as clickable examples)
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
   The browser opens at <http://127.0.0.1:7860>. Stop it with **Ctrl + C** in PowerShell.

Next time, just run `.\.venv\Scripts\Activate.ps1` and `python app.py`.

To show it on another device for a moment, run `python app.py --share`. It prints a temporary public `gradio.live` link.

## Adding the real models

1. **CNN:** copy the `.keras` file saved by `ModelCheckpoint` to `models/cnn.keras`.
2. **YOLO:** copy `runs/detect/train/weights/best.pt` to `models/yolo_best.pt`.
3. Restart the app. The two lines at the top turn green when a model loads. A red line tells you which file it could not find.

Using other file names or folders? Change `model_path` in `config.yaml` instead. Windows paths work with forward slashes, e.g. `C:/Users/chamith/project/best.pt`.

### CNN settings to check in `config.yaml`

- `image_size`: must match the size used in `image_dataset_from_directory` (default `[224, 224]`).
- `rescale`: `auto` (default) checks whether the model has a `Rescaling(1./255)` layer. If it does, the app sends raw 0–255 pixels; if not, the app divides by 255. Set it to `model` or `app` to force one.
- `class_names` and `threshold`: the app assumes `Target_Absent = 0` and `Target_Present = 1` (alphabetical, as Keras sorts the folders). It works with a 1-unit sigmoid output or a 2-unit softmax output.

## Filling the Results tab

Drop files in `results/` and click **Reload results folder**. All are optional:

| File | Where it comes from |
|---|---|
| `metrics.csv` | Write it by hand or from code, one row per model, e.g. `model,accuracy,precision,recall,f1,mAP50,inference_ms` |
| `cnn_history.csv` | Add `keras.callbacks.CSVLogger("cnn_history.csv")` to the `callbacks` in `model.fit`. The app plots loss and accuracy. |
| `yolo_results.csv` | Copy `runs/detect/train/results.csv`. The app plots box loss and mAP. |
| any `.png` / `.jpg` | e.g. `cnn_confusion_matrix.png`, or `confusion_matrix_normalized.png` and `BoxPR_curve.png` from `runs/detect/train/`. The file name becomes the caption. |

## Troubleshooting

- **App closes with `LLVM ERROR: ... registered more than once`:** this is a clash between PyTorch and TensorFlow. `app.py` already loads PyTorch first to avoid it. If you edit the code, keep `import torch` above any TensorFlow/Keras import.
- **Webcam tab shows nothing:** allow camera access in the browser and press the record button on the camera box. Use Chrome or Edge.
- **Webcam is slow:** lower `yolo.image_size` in `config.yaml` (for example to `320`).
- **Port 7860 is busy:** change `app.port` in `config.yaml`.
