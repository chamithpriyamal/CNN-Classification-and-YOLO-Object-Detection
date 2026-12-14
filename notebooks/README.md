# Notebooks

| Notebook | Owner | Status |
|---|---|---|
| `cnn_baseline.ipynb` | Member 2 (Amit) | done: baseline CNN, curves, diagnosis |
| `cnn_optimized.ipynb` | Member 3 (Shahana) | updated optimization run; prior metrics remain in `outputs/optimized/`, revised metrics and test-set caveat in `outputs/optimized_revision/` |
| `cnn_optimized_extra.ipynb` | Member 3 (Shahana) | done: follow-up experiments (LR, batch size, ReduceLROnPlateau, SpatialDropout2D) on Colab; **final CNN = `D_bs8`** (test acc 0.848, F1 0.839); outputs in `outputs/optimized_extra/` |
| `yolo11n.ipynb` | Member 4 (Chamith) | done: YOLO11n fine-tuning (3 runs, selected on val), test metrics, example detections, CNN comparison; outputs in `outputs/yolo/` |

## cnn_baseline.ipynb (Milestone 2, steps 6–8)

A custom CNN from scratch, trained as a **baseline** (no dropout, no L2, no augmentation), followed by a diagnosis of under/overfitting. It uses the frozen FINAL split (seed 42) loaded with Option A (`Classification/{train,val,test}/{Target_Absent,Target_Present}`).

**The test set is not used.** All numbers below are validation numbers.

### Settings (keep these the same when comparing against the baseline)

| | |
|---|---|
| Input | 224 × 224 RGB, resized on load; `Rescaling(1/255)` is the first layer of the model |
| Architecture | 4 × (Conv2D 3×3, ReLU, MaxPool 2×2) with 32, 64, 128, 128 filters → Flatten → Dense(128, ReLU) → Dense(1, sigmoid) |
| Parameters | 3,452,353 |
| Loss / optimizer | binary cross-entropy / Adam, learning rate 1e-3 |
| Batch size / epochs | 16 / 30 fixed (no EarlyStopping, no ModelCheckpoint) |
| Seed | 42 |
| Labels | `Target_Absent = 0`, `Target_Present = 1` (Keras sorts folders alphabetically) |
| Environment | Python 3.12.7, TensorFlow 2.21.0, Keras 3.15.1, CPU (Apple Silicon Mac) |

### Baseline results (validation set, 33 images)

| | |
|---|---|
| Train accuracy | 100% from epoch 16 |
| Val accuracy | best 87.9% (epoch 4), final 81.8% |
| Val loss | lowest 0.530 (epoch 9), final 3.464 |
| Final precision / recall / F1 | 0.867 / 0.765 / 0.812 |
| Confusion matrix | TN 14, FP 2, FN 4, TP 13 |
| Majority-class accuracy (val) | 51.5% |

**Diagnosis: overfitting.** Training accuracy reaches 100% while validation loss rises from epoch 9 onward (0.53 → 3.46). The model has about 3.45M parameters and only 154 training images. There is no sign of underfitting.

**Errors (6 of 33):** 4 missed mugs (two are small and turned away so the cat face is not visible, two are in scenes not seen in training) and 2 false positives (black cups; an empty room predicted present with P = 1.00). The validation set is small, so one image is about 3% accuracy.

### Saved outputs (`outputs/baseline/`)

| File | Content |
|---|---|
| `baseline_curves.png` | train/val loss and accuracy curves |
| `baseline_history.csv` | per-epoch log (Keras CSVLogger, usable by the demo app as `cnn_history.csv`) |
| `baseline_diagnosis_numbers.csv` | numbers used in the diagnosis |
| `baseline_val_metrics.csv` | accuracy, precision, recall, F1 on val |
| `baseline_confusion_matrix_val.png` | validation confusion matrix |
| `baseline_val_errors.png` | the misclassified validation images |
| `class_balance.csv` | positive/negative counts per split |
| `baseline_run_record.csv` | seed, settings and software versions |
| `baseline_cnn.keras` | complete baseline model, final epoch (**not in git**, ignored by `.gitignore`; ask Amit or use a Release) |

### How to run it (macOS)

1. Put the FINAL dataset next to the repo, e.g. `Deep_Learning/mug_dataset_FINAL/` (containing `Classification/`). Unzip with the Terminal `unzip` command, then `chmod -R u+rwX mug_dataset_FINAL`.
2. Create an environment with Python 3.11–3.12 (TensorFlow does not support the newest Python versions yet):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install tensorflow scikit-learn pandas matplotlib pillow jupyter ipykernel
   python -m ipykernel install --user --name mugcnn --display-name "Python (mugcnn)"
   ```
3. Start Jupyter from the repo folder and select the **Python (mugcnn)** kernel:
   ```bash
   python -m jupyter notebook notebooks/cnn_baseline.ipynb
   ```
4. Run all cells (Kernel → Restart & Run All). The notebook looks for `Classification/` in a few usual places; if it is elsewhere, set `DATA_ROOT` in the "Settings" cell.

Training takes about 1–2 minutes on a laptop CPU.

### For Member 3: how to continue from this baseline

- Use the same split, seed (42), image size (224 × 224) and batch size (16) so the comparison with the baseline is fair, or state clearly what you changed.
- Select the final model on **validation** performance. Do not tune on the test set. Evaluate the chosen model on the test set once.
- Suggested starting points from the diagnosis: training-only data augmentation, dropout, L2, a smaller dense layer or lower learning rate, and EarlyStopping / ModelCheckpoint on `val_loss` (the baseline's best epoch was 9).
- The baseline's per-epoch curves are in `outputs/baseline/baseline_history.csv`, so the comparison plot can be drawn without retraining.
