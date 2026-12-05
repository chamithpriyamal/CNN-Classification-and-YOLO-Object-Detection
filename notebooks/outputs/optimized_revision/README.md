# Submitted CNN optimization revision

The executed notebook selects `opt_D` using validation performance, then reports its test result on 33 images. The CSV files here record the notebook's printed test metrics and confusion matrix. `baseline_test_reference.csv` contains the three-decimal values printed by the notebook.

The notebook states that an earlier model's test errors informed the later stronger augmentation used in `opt_D`. Treat its test score as potentially optimistic rather than as an untouched final test. The submitted model archive is not copied into this repository. It was confirmed to load locally with TensorFlow 2.21.0 and Keras 3.15.1; the notebook output records Keras 3.13.0.
