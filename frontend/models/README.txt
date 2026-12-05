The final models used by the demo (both are in git):

  cnn.keras       final CNN = D_bs8 (notebooks/cnn_optimized_extra.ipynb), Target_Absent=0, Target_Present=1
  yolo_best.pt    final YOLO = yolo11n run A_640 (notebooks/yolo11n.ipynb), trained at image size 640

To try other models, change the paths in config.yaml.
The app still opens if one is missing and tells you which file it could not find.
