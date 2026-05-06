# Happy vs Sad Image Classifier

A binary image classifier built with TensorFlow/Keras that detects whether a person in an image appears **happy** or **sad**. Trained on a custom dataset using a convolutional neural network (CNN).

---

## Overview

This project walks through the full machine learning pipeline:
- Cleaning and preprocessing image data
- Loading and normalizing a dataset with TensorFlow
- Building and training a CNN from scratch
- Evaluating model performance
- Testing on new images
- Saving the trained model to Google Drive

---

## Model Architecture

The model is a Sequential CNN with the following layers:

| Layer | Output Shape | Params |
|---|---|---|
| Conv2D (16 filters, 3x3) | (254, 254, 16) | 448 |
| MaxPooling2D | (127, 127, 16) | 0 |
| Conv2D (32 filters, 3x3) | (125, 125, 32) | 4,640 |
| MaxPooling2D | (62, 62, 32) | 0 |
| Conv2D (16 filters, 3x3) | (60, 60, 16) | 4,624 |
| MaxPooling2D | (30, 30, 16) | 0 |
| Flatten | (14400,) | 0 |
| Dense (256, ReLU) | (256,) | 3,686,656 |
| Dropout (0.5) | (256,) | 0 |
| Dense (1, Sigmoid) | (1,) | 257 |

- **Loss:** Binary Crossentropy
- **Optimizer:** Adam
- **Epochs:** 20

---

## Dataset

The dataset was collected manually and consists of images of happy and sad people organized into two folders:

```
data/
├── happy/
└── sad/
```

Images are resized to **256x256** and normalized to [0, 1]. The data is split:
- 70% training
- 20% validation
- 10% test

> The dataset is not included in this repo. To run the notebook, add your own images to Google Drive following the folder structure above.

---

## Setup & Usage

This notebook is designed to run in **Google Colab**.

1. Upload the notebook to Colab or open it directly from GitHub
2. Mount your Google Drive when prompted
3. Place your dataset in `MyDrive/CNNClassifier/data/` with `happy/` and `sad/` subfolders
4. Update the config block at the top of the notebook if your paths differ
5. Run all cells top to bottom

---

## Requirements

All dependencies are installed in the first cell:

```
tensorflow
opencv-python
matplotlib
```

---

## Results

The model achieved high accuracy on the validation set over 20 epochs. Performance metrics (Precision, Recall, Accuracy) are evaluated on a held-out test set at the end of the notebook.

---

## File Structure

```
happy-sad-image-classifier/
├── CNNImageClassifier.ipynb   # Main notebook
├── .gitignore
└── README.md
```

> Trained model weights (`imageclassifier.keras`) are saved to Google Drive and excluded from this repo via `.gitignore`.
