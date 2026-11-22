Put the trained models here (or change the paths in config.yaml):

  cnn.keras       the CNN classifier saved by ModelCheckpoint (Target_Absent=0, Target_Present=1)
  yolo_best.pt    YOLO weights, copied from runs/detect/train/weights/best.pt

The app still opens if one is missing and tells you which file it could not find.
