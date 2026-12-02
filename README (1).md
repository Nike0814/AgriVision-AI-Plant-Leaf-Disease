# AgriVision AI: Plant Leaf Disease Classification

IML mini project, Unitedworld Institute of Technology (CSE Cyber Security).
Course: Introduction to Machine Learning. Faculty: Dr. Arpita Maheriya.

Team: Niketan Dwivedi (KU2507U0700), Ranvir Rajput (2000016662), Janvi Bulsara (KU2507U0703)

## What this project does

It classifies a photo of a plant leaf into one of 38 crop-disease classes (14 crops) using the PlantVillage dataset.
Two experiments were run:

1. Tomato only (10 classes, 18,160 images): SVM and Random Forest on hand-made colour and edge features, compared with a fine-tuned MobileNetV2.
2. All 38 classes (54,305 images): fine-tuned MobileNetV2.

Grad-CAM heat maps and a Gradio demo app were used to inspect the predictions.

## Results (held-out test sets)

| Experiment | Model | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| Tomato, 2,724 test images | SVM | 88.8% | 0.857 |
| Tomato, 2,724 test images | Random Forest | 91.0% | 0.902 |
| Tomato, 2,724 test images | MobileNetV2 | 94.5% | 0.932 |
| All 38 classes, 8,146 test images | MobileNetV2 | 98.3% | 0.979 |

33 of the 38 classes reach an F1-score of at least 0.95.

## Method

- Stratified 70/15/15 train, validation and test split with seed 42
- Balanced class weights to handle class imbalance
- Augmentation: flip, rotation, zoom, contrast
- MobileNetV2 pretrained on ImageNet: first train the new head, then fine-tune the top layers with a small learning rate
- Early stopping and learning-rate reduction on validation loss

## Files

- `train_38_classes.py`: full training and evaluation code for the 38-class experiment (written for Kaggle with a GPU)
- `AgriVision_AI_Report.pdf`: full project report with all results, figures and per-class tables
- `requirements.txt`: Python packages

## How to run

1. Download the PlantVillage dataset from Kaggle (abdallahalidev/plantvillage-dataset).
2. Set `color_dir` in `train_38_classes.py` to the dataset's `color` folder.
3. Install the packages and run `python train_38_classes.py`.

## Limitations

- PlantVillage photos are lab-style with plain backgrounds, so accuracy on real field photos is expected to be lower and was not measured.
- Several photos of the same leaf may fall into both train and test, which can inflate scores.
- The model is often over-confident and only knows the 38 classes.
- Each model was trained once, and the classical baselines were run on tomato only.
