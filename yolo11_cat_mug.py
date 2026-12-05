"""
Deep Learning Final Project 2026
Member 4 - YOLO Object Detection
Target: Cat Mug

Author: Umesha
Model: YOLO11n (pretrained)
Seed: 42
"""

from ultralytics import YOLO
import torch
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ENVIRONMENT INFORMATION

print("=" * 60)
print("YOLO11 Cat Mug Detection")
print("=" * 60)

print(f"Torch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("Device: CPU")

print("=" * 60)

# DATASET

DATA_YAML = r"C:\Users\hp\OneDrive - Turun ammattikorkeakoulu\Desktop\Mug Project\mug_dataset_FINAL\Dataset\data.yaml"

if not os.path.exists(DATA_YAML):
    raise FileNotFoundError(f"Dataset YAML not found:\n{DATA_YAML}")

print("Dataset found.")
print(DATA_YAML)

# LOAD PRETRAINED YOLO11n

print("\nLoading YOLO11n pretrained model...")

model = YOLO("yolo11n.pt")

# TRAINING

print("\nStarting training...\n")

# results = model.train(
#     data=DATA_YAML,
#     epochs=30,
#     imgsz=320,
#     batch=2,
#     workers=0,
#     seed=42,
#     project="mug_project",
#     name="yolo11_cat_mug",
#     pretrained=True
# )

print("\nUsing previously trained model.")

# LOAD BEST MODEL

BEST_MODEL = r"C:\Users\hp\Downloads\mug_project\runs\detect\mug_project\yolo11_cat_mug-3\weights\best.pt"

print("\nLoading best model:")
print(BEST_MODEL)

best_model = YOLO(BEST_MODEL)

# TEST EVALUATION

print("\nRunning TEST evaluation...\n")

metrics = best_model.val(
    data=DATA_YAML,
    split="test"
)

print("\n===== TEST RESULTS =====")

try:
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP@0.5:", metrics.box.map50)
except:
    print(metrics)

# PREDICTIONS ON TEST SET

TEST_IMAGES = (
    r"C:\Users\hp\OneDrive - Turun ammattikorkeakoulu"
    r"\Desktop\Mug Project\mug_dataset_FINAL\Dataset\images\test"
)

print("\nGenerating prediction images...\n")

best_model.predict(
    source=TEST_IMAGES,
    save=True,
    conf=0.25
)

print("\nPrediction images saved.")

# FINISHED

print("\n" + "=" * 60)
print("YOLO PROJECT COMPLETED")
print("=" * 60)

print("""
Outputs:

1. best.pt
2. results.png
3. confusion_matrix.png
4. prediction images
5. precision
6. recall
7. mAP@0.5
""")