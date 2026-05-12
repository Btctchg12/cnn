# CNN Models

## Purpose

Each image chip is linked to a cluster label that represents a geometry-based agricultural landscape archetype. By training CNN models on satellite images, this module tests whether image-based spatial and spectral patterns can predict the pseudo-cluster labels. It also compares different CNN models and identifies which model performs best for predicting the cluster labels from satellite imagery.


## Module Overview

The CNN module includes the full workflow for preparing image datasets, training multiple CNN models, evaluating their performance, and saving outputs for model comparison.

The main models tested include:

- SimpleCNN
- CNN with Batch Normalization and Dropout
- ResNet18
- ResNet50
- EfficientNet-B0


## Workflow

1. **Dataset Splitting**

   The dataset is split into training, validation, and test sets using an 80% / 10% / 10% structure.
   The split is stratified by cluster label to preserve similar label distributions across train,
   validation, and test sets.

   For the 2300-sample experiment, `cnn_2300_M_split.py` first creates a proportional 2300-sample
   subset while preserving the country-cluster distribution, and then splits it into train,
   validation, and test CSV files.

   For the 5000-sample experiment, `cnn_5000_split.py` directly splits the full labeled dataset
   into train, validation, and test CSV files without downsampling.

2. **Image Loading**

   `cnn_dataset_5000.py` and `cnn_dataset_2300.py` load the label/split CSV files and use `chip_id`
   and `country` to locate the corresponding `window_a` and `window_b` satellite `.tif` images in
   the `ftwsubset_final` folder. The two windows are then combined into a multi-channel CNN input.

3. **Class Imbalance Handling**

   Since the cluster labels are imbalanced, weighted CrossEntropyLoss is used in training.

   This gives higher loss weights to minority classes, helping the model avoid only favoring the majority class.

4. **Model Training**

   Each epoch means the model goes through the full training set once. After each epoch, the model is evaluated on the validation set. If the current epoch has a higher validation macro-F1 than previous epochs, its checkpoint is saved as `best_model.pth`.

   Validation macro-F1 is used as the main epoch selection metric because it gives equal importance to each cluster class, which is useful when the cluster distribution is imbalanced.

   The files in `experiments_2300` are trained on the reduced 2300-sample dataset. This smaller dataset is used for faster model testing and architecture comparison. The files in `experiments_5000` are trained on the full 5000-sample dataset, which provides a more complete training set for final model evaluation.

5. **Final Evaluation**

   The best saved model is evaluated on the validation or test split.

   Evaluation metrics include:

   - Accuracy
   - Macro-F1
   - Weighted-F1
   - Balanced accuracy
   - Per-class recall
   - Confusion matrix




## Inputs

- `labeled_geometry_features.csv`

  The original dataset containing chip IDs, countries, and pseudo-cluster labels generated from the clustering module.

- `ftwsubset_final/`

  The root folder containing satellite images. The dataset classes use the `country` and `chip_id`
  values from the split CSV files to locate the corresponding `window_a` and `window_b` `.tif` images.

  Expected local folder structure:

  ```text
  geofarmer-project-clustering/
  ├── src/
  ├── models/
  ├── notebooks/
  ├── labeled_geometry_features.csv
  └── ftwsubset_final/
