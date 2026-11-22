Files the Results tab picks up (all optional; click "Reload results folder" after adding):

  metrics.csv        CNN vs YOLO comparison table, one row per model, any columns you like, e.g.
                     model,accuracy,precision,recall,f1,mAP50,inference_ms
  cnn_history.csv    Keras training log: add keras.callbacks.CSVLogger("cnn_history.csv") to model.fit
  yolo_results.csv   copy of runs/detect/train/results.csv from Ultralytics
  *.png / *.jpg      any other plots, e.g. cnn_confusion_matrix.png, yolo_confusion_matrix.png,
                     yolo_PR_curve.png (Ultralytics saves these in runs/detect/train/)
                     The file name becomes the caption.
