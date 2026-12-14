# Deep Learning Final Project 2026
## Group Work Plan – Mug Classification and Object Detection

*Project:* CNN Classification and YOLO Object Detection  
*Target object:* One specific mug: the **black mug with a white cat face** (the same physical design for all four members)  
*Group size:* 4 members (approved by the teacher)  
*Members (since 2026-12-08):* Member 1 Umesha, Member 2 Amit, Member 3 Shahana, Member 4 Chamith  
*Total dataset:* at least 200 unique images (about 100 positive, 100 negative)

**Target definition:** An image is *positive* if the black mug with the white cat face is visible, fully or partly. Every other mug, including other black mugs and mugs with other prints, is *not* the target. An image with only such mugs is a negative.

### 1. Dataset Collection and Annotation – Everyone

Each member is responsible for collecting and annotating their own images. Collect about 55 per person, so that blurry shots and near-duplicates can be removed and the group still has at least 200 unique images.

| Member | Positive images | Negative images | Collect | Keep (minimum) |
|---|---:|---:|---:|---:|
| Member 1 | 25–28 | 25–27 | ~55 | 50 |
| Member 2 | 25–28 | 25–27 | ~55 | 50 |
| Member 3 | 25–28 | 25–27 | ~55 | 50 |
| Member 4 | 25–28 | 25–27 | ~55 | 50 |
| *Total* | *~100+* | *~100+* | *~220* | *200* |

*Positive images:*
- The cat-face mug must be visible.
- Take pictures from different angles, distances (scales) and positions.
- Use different backgrounds and lighting conditions.
- Include partially hidden (occluded) mugs and mugs next to other objects.
- Take photos in several short sessions (different rooms, days or times), not all in one burst.

*Negative images:*
- The cat-face mug must not be visible.
- Include empty tables, different objects and **challenging negatives**: other black mugs, mugs with other prints, cups and similar shapes.
- Use the same rooms and backgrounds as the positives, so the CNN cannot learn the background instead of the mug.

*Annotation responsibilities:*
- Each member annotates their own positive images using CVAT (or a comparable tool such as makesense.ai).
- Draw tight bounding boxes around **every** visible instance of the target mug. Do not box other mugs, reflections or pictures of the mug.
- Export YOLO TXT labels: one line per object, `class_id x_center y_center width height`, coordinates normalized to [0, 1].
- Use class ID 0 for the mug.
- Negative images get an **empty .txt label file** with the same name as the image.
- Check annotations visually before submitting them.

*Naming:* prefix every file with the member and a session number, for example `m1_s02_pos_014.jpg`. The prefixes are fixed photo IDs assigned before the role change: `m1_` = Chamith's photos, `m2_` = Amit's, `m3_` = Shahana's, `m4_` = Umesha's. The session number is needed for the leakage-aware split in section 2.

*Data ethics:* Only use photos you are allowed to share. Do not include identifiable people (faces), screens with personal information, or other sensitive details.

### 2. Combining and Preparing the Dataset

After everyone finishes collecting and annotating:

- Combine all four members' images and annotations.
- Check image quality, filenames, EXIF rotation and duplicate or near-duplicate images.
- Create one common **leakage-aware** split, done **before** any augmentation:
  - Training: 70% (about 140 images)
  - Validation: 15% (about 30 images)
  - Testing: 15% (about 30 images)
- Split by **photo session**, not by single image: near-duplicates and all photos from the same short session stay in the same split. A random per-image split would leak almost identical photos into validation and test.
- Preserve the positive/negative balance in each split (about 15 positive and 15 negative in validation and in test).
- Use exactly the same image membership for CNN and YOLO.

*Detection dataset (YOLO):*

```
Dataset/
  images/  train/  val/  test/
  labels/  train/  val/  test/
  data.yaml
```

`images/train/photo01.jpg` matches `labels/train/photo01.txt`.

```yaml
path: /path/to/Dataset
train: images/train
val: images/val
test: images/test
names:
  0: cat_mug
```

*Classification dataset (CNN, Option A from the lectures):*

```
Classification/
  train/  Target_Absent/  Target_Present/
  val/    Target_Absent/  Target_Present/
  test/   Target_Absent/  Target_Present/
```

- Built from the same split, using copies of the same images (or a script that creates them).
- Keras infers labels alphabetically: **Target_Absent = 0, Target_Present = 1**. These image-level labels are different from the YOLO class ID 0, which means "the cat mug object".
- An image with the target plus other objects is Target_Present.

### 3. Technical Work Distribution

*Member 1 – Dataset Management and Final Check*
- Collect and annotate about 55 images.
- Combine everyone's datasets and remove duplicates and bad shots.
- Make the session-based, stratified 70/15/15 split and keep a split list (filename → split) that both models use.
- Build the `Dataset/` folders, `data.yaml` and the `Classification/` folders (or the script that generates them).
- Check dataset structure, class balance, empty negative labels and annotation quality.
- Prepare the dataset description and the positive/negative counts per split (Milestone 1 deliverable).
- Coordinate the final report and do the final check of all deliverables.

*Member 2 – CNN Baseline*
- Collect and annotate about 55 images.
- Load the data with `tf.keras.utils.image_dataset_from_directory()` using `label_mode="binary"`, `shuffle=True` for training and `shuffle=False` for validation and test.
- Choose and explain the input size (for example 128×128 or 150×150) and add `layers.Rescaling(1./255)` as the first layer, because the loader does not normalize pixels.
- Build a custom CNN from scratch (no pretrained backbone) with at least four `Conv2D` + ReLU + `MaxPooling2D` blocks, then `Flatten` or `GlobalAveragePooling2D`, a `Dense` ReLU layer and **one sigmoid output**.
- Compile with binary cross-entropy and Adam.
- Train the baseline for a fixed number of epochs **without** dropout, L2 regularization or data augmentation.
- Record training and validation accuracy and loss curves.
- Fix the random seed and record the TensorFlow/Keras and Python versions.

*Member 3 – CNN Optimization*
- Collect and annotate about 55 images.
- Diagnose the baseline using both curves, following the lecture's bias/variance "recipe":
  - High bias (low training accuracy, underfitting): bigger network or train longer.
  - High variance (large training–validation gap, overfitting): more data, augmentation or regularization.
- Run at least one justified improvement experiment, changing one thing at a time, for example:
  - Training-only data augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`).
  - `Dropout` (rate 0.2–0.5) before the dense layers, or `SpatialDropout2D` after conv blocks.
  - L2 regularization (`kernel_regularizer=regularizers.l2(λ)`).
  - Model capacity or training duration.
- Tune hyperparameters if needed: learning rate, optimizer (Adam, RMSprop, SGD with momentum) and batch size, using manual or grid search. Use only the validation set, and train a fresh model for each trial.
- Use the callbacks from the lectures:
  - `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`
  - `ModelCheckpoint("best_cnn.keras", monitor="val_loss", save_best_only=True)`
  - Optional: `ReduceLROnPlateau` or `LearningRateScheduler`.
  - Explain which validation metric is monitored and why.
- Compare baseline and improved models in one table.
- Select the final CNN by **validation** performance (not by the smallest train–validation gap alone).
- Evaluate it once on the held-out test set: accuracy, precision, recall, F1-score and confusion matrix. Interpret the false positives and false negatives.
- Save the best complete model as `.keras`.

*Member 4 – YOLO Object Detection*
- Collect and annotate about 55 images.
- Before training, validate paths, class ID 0, normalized boxes, empty negative labels and that the split matches the CNN split.
- Fine-tune a pretrained Ultralytics **YOLO11n** model (`yolo11n.pt`, COCO-pretrained), the default recommended in the lectures. Do not train from scratch.
- Follow the Roboflow YOLO11 custom-dataset workflow, but **keep our own 70/15/15 split** and do not let any tool re-split or replace the data.
- Use only training and validation data for training and model selection, and keep `best.pt`.
- State the exact Ultralytics version, model, pretrained weights, epochs, image size (for example 640), batch size and device (CPU/GPU).
- Evaluate the best detector on the test set (`model.val(data="data.yaml", split="test")`): precision, recall and mAP@0.5. State the evaluation settings used (confidence and IoU thresholds, NMS) and explain that detection is judged on both the class and the box location (IoU).
- Prepare annotated prediction images with boxes and confidence scores: correct detections, missed mugs and false detections.
- Provide reproducible inference code.

### 4. Final Work – Everyone

All four members will participate in:
- Reviewing CNN and YOLO results.
- Comparing classification (one label per image) and object detection (class plus box for every mug).
- Discussing model limitations and mistakes, including the effect of a small dataset.
- Writing the final group report.
- Preparing and delivering the final presentation.
- Documenting individual contributions and challenges.

The report must:
- Describe dataset and annotation decisions, CNN baseline and tuning, YOLO training and results, and failures and limitations.
- Keep **validation results and held-out test results clearly separate**.
- Describe the division of tasks, active/passive participation (name any passive member), challenges and teamwork reflections.

### 5. Final Deliverables

1. **Milestone 1:** Dataset ZIP with split images, YOLO labels (empty .txt for negatives), `data.yaml`, the `Classification/` folders or the script to make them, a short collection/annotation description, and positive/negative counts per split.
2. **Milestone 2:** Runnable, commented CNN notebook with baseline and optimized models, seed and software versions.
3. **Milestone 2:** CNN training curves, experiment comparison table, test metrics, confusion matrix and the best model (`.keras`).
4. **Milestone 3:** YOLO training and inference notebook or scripts, exact model/version and settings, and best weights (`best.pt`).
5. **Milestone 3:** YOLO test metrics (precision, recall, mAP@0.5) and annotated prediction images, including failures.
6. Final group report and presentation.

### 6. Timeline

| Step | Owner | Deadline |
|---|---|---|
| All images collected and annotated | Everyone | *(set date)* |
| Combined dataset, final split, `data.yaml`, `Classification/` | Member 1 | *(set date)* |
| CNN baseline | Member 2 | *(set date)* |
| CNN optimization and test evaluation | Member 3 | *(set date)* |
| YOLO fine-tuning and test evaluation | Member 4 | *(set date)* |
| Report and presentation | Everyone, led by Member 1 | *(set date)* |

Members 2–4 cannot start real training until the split is final, so the dataset deadline should come first.

### 7. Important Notes

- Do not use test images for model tuning. The test set is used once, at the end, for each model.
- Split first, then augment only the training set. Augmented copies do not count toward the 200 images.
- CNN and YOLO must use identical dataset splits.
- Keep all original images and annotation files.
- Use different backgrounds and photography conditions to improve dataset diversity.
- Fix random seeds and record library versions so results can be reproduced.
- Each member should understand the complete project, not only their assigned task.
- Record individual contributions throughout the project.
