# Brain Tumor MRI Classification Using Deep Learning

A comparative deep learning project for multi-class brain tumor classification using MRI images. This project investigates transfer learning and fine-tuning strategies with EfficientNet architectures to distinguish between glioma, meningioma, pituitary tumors, and non-tumor cases.

## Overview

Brain tumor classification from Magnetic Resonance Imaging (MRI) plays an important role in medical image analysis. Deep learning approaches offer the potential to identify complex imaging patterns and support the development of automated image classification systems.

This project implements and compares two convolutional neural network experiments based on ImageNet-pretrained EfficientNet architectures.

The primary objective is to evaluate the performance of different transfer learning configurations and investigate how architectural and training strategy modifications affect multi-class classification performance.

Two experiments were conducted:

* **Experiment 1:** EfficientNetB0 – Initial Model
* **Experiment 2:** EfficientNetB3 – Improved Model

The improved experiment achieved a test accuracy of **92.44%**, compared with **85.56%** in the initial experiment.

## Key Features

### Deep Learning Architectures

* EfficientNetB0 and EfficientNetB3 backbones
* ImageNet-pretrained weights
* Transfer learning and fine-tuning
* Custom classification heads for four-class prediction

### Training and Optimization

* Image augmentation to improve generalization
* Batch normalization and dropout regularization
* Adam optimizer with experiment-specific learning rates
* Early stopping to reduce unnecessary training
* ReduceLROnPlateau for adaptive learning rate adjustment
* Model checkpointing to preserve selected model weights

### Comprehensive Evaluation

* Accuracy, precision, recall, and F1-score
* Macro-averaged ROC-AUC
* Confusion matrix analysis
* Training and validation accuracy/loss curves
* Class-wise performance evaluation

## Dataset

The project uses the **Brain Tumor MRI Dataset** by Masoud Nickparvar, obtained from Kaggle.

**Dataset source:** [https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

### Dataset Overview

* Total images: 7,200
* Training images: 5,600
* Testing images: 1,600
* Number of classes: 4

| Class | Description |
|---|---|
| Glioma | MRI images showing glioma tumors |
| Meningioma | MRI images showing meningioma tumors |
| No Tumor | MRI images without a detected tumor |
| Pituitary | MRI images showing pituitary tumors |

### Data Splitting

The original training directory was divided into training and validation subsets using an 85/15 split with a fixed random seed (42).

| Subset | Number of Images |
|---|---|
| Training | 4,760 |
| Validation | 840 |
| Testing | 1,600 |
| **Total** | **7,200** |

The test set contains 400 images per class.

## Methodology

### 1. Data Preprocessing and Augmentation

MRI images were resized according to the input requirements of each architecture.

Data augmentation was applied during training to improve model generalization.

The implemented augmentation techniques included:

* Random horizontal flipping
* Random rotation
* Random zoom
* Random contrast adjustment

### 2. Transfer Learning

Both experiments used EfficientNet architectures initialized with ImageNet-pretrained weights.

The original classification layers were replaced with custom classification heads designed for four-class prediction.

### 3. Fine-Tuning

After the initial training stage, selected layers of the pretrained backbone were unfrozen to allow further adaptation to MRI image features.

Batch normalization layers were kept frozen during fine-tuning in Experiment 2 to support more stable training.

### 4. Model Architecture

**Experiment 1 – EfficientNetB0**

* Input size: 224 × 224
* Batch size: 32
* Global Average Pooling
* Batch Normalization
* Dropout
* Dense layer with 256 units
* Softmax output layer

**Experiment 2 – EfficientNetB3**

* Input size: 300 × 300
* Batch size: 16
* Global Average Pooling
* Batch Normalization
* Dropout
* Dense layer with 256 units
* Additional Batch Normalization
* Softmax output layer

### 5. Training Strategy

Both experiments followed a two-stage training strategy:

**Stage 1 – Feature Extraction**

The pretrained backbone was frozen while the custom classification head was trained.

**Stage 2 – Fine-Tuning**

Selected backbone layers were unfrozen and trained with a lower learning rate to adapt pretrained features to the target dataset.

Early stopping, learning rate scheduling, and model checkpointing were used to manage training and preserve selected model weights.

## Experimental Setup

The two experiments used different architectural and optimization configurations.

| Configuration | Experiment 1 | Experiment 2 |
|---|---|---|
| Architecture | EfficientNetB0 | EfficientNetB3 |
| Input Size | 224 × 224 | 300 × 300 |
| Batch Size | 32 | 16 |
| Initial Learning Rate | 1e-3 | 3e-4 |
| Label Smoothing | Not used | 0.03 |
| Fine-Tuned Layers | Last 30 layers | Last 60 layers |
| Batch Normalization During Fine-Tuning | Not specifically frozen | Frozen |
| Best Model Selection | Early stopping weights | Best checkpoint loaded |
| Optimizer | Adam | Adam |

> **Note:** Since multiple architectural and training configurations changed between experiments, the observed performance improvement cannot be attributed exclusively to the EfficientNetB3 architecture.

## Results

### 1. Overall Model Performance

The improved experiment achieved higher performance across all reported evaluation metrics.

| Evaluation Metric | EfficientNetB0 | EfficientNetB3 |
|---|---|---|
| Test Accuracy | 85.56% | 92.44% |
| Macro Precision | 0.8597 | 0.9264 |
| Macro Recall | 0.8556 | 0.9244 |
| Macro F1-score | 0.8505 | 0.9227 |
| Macro ROC-AUC | 0.9706 | 0.9852 |
| Test Loss | 0.5323 | 0.3913 |

### 2. Class-wise Performance

**Experiment 1 – EfficientNetB0**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Glioma | 0.8938 | 0.7150 | 0.7944 |
| Meningioma | 0.8550 | 0.7225 | 0.7832 |
| No Tumor | 0.8859 | 0.9900 | 0.9351 |
| Pituitary | 0.8040 | 0.9950 | 0.8894 |

**Experiment 2 – EfficientNetB3**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Glioma | 0.9666 | 0.7950 | 0.8724 |
| Meningioma | 0.8723 | 0.9050 | 0.8883 |
| No Tumor | 0.9302 | 1.0000 | 0.9639 |
| Pituitary | 0.9366 | 0.9975 | 0.9661 |

### 3. Training Performance

**Experiment 1 – EfficientNetB0**

*Accuracy Curve*

![Experiment 1 Accuracy Curve](images/exp1_B0_accuracy_curve.png)

> **Note:** A sharp drop in training accuracy and a rise in loss are visible at epoch 25, coinciding with the start of fine-tuning. In this experiment, the weights restored after fine-tuning corresponded to the first fine-tuning epoch rather than the best Stage 1 checkpoint, which may have contributed to the lower test performance.


*Loss Curve*

![Experiment 1 Loss Curve](images/exp1_B0_loss_curve.png)

**Experiment 2 – EfficientNetB3**

*Accuracy Curve*

![Experiment 2 Accuracy Curve](images/exp2_B3_accuracy_curve.png)

*Loss Curve*

![Experiment 2 Loss Curve](images/exp2_B3_loss_curve.png)

### 4. Confusion Matrix Analysis

**Experiment 1 – EfficientNetB0**

![Experiment 1 Confusion Matrix](images/exp1_B0_confusion_matrix.png)

**Experiment 2 – EfficientNetB3**

![Experiment 2 Confusion Matrix](images/exp2_B3_confusion_matrix.png)

### 5. Performance Highlights

* Test accuracy improved from 85.56% to 92.44%.
* Macro F1-score increased from 0.8505 to 0.9227.
* Macro ROC-AUC reached 0.9852 in Experiment 2.
* Glioma recall improved from 0.7150 to 0.7950.
* Meningioma recall improved from 0.7225 to 0.9050.
* No Tumor and Pituitary achieved particularly high recall values in the improved experiment.

Despite the overall improvement, glioma remained the most challenging class in terms of recall.

## Limitations

* The experiments were conducted using a publicly available MRI dataset and do not establish clinical diagnostic performance.
* The observed results may depend on the dataset composition and splitting strategy.
* Potential patient-level overlap or near-duplicate images across data splits has not yet been independently investigated.
* Multiple training configurations changed between experiments; therefore, the individual contribution of each modification cannot be isolated.
* The models have not undergone external validation using an independent clinical dataset.
* Class-wise performance differences indicate that further optimization is needed, particularly for glioma classification.

## Future Work

Potential directions for further development include:

* Investigating class imbalance and class-weighted training strategies.
* Improving glioma classification through targeted augmentation and optimization.
* Exploring additional architectures such as EfficientNetB4 and ConvNeXt.
* Applying explainability techniques such as Grad-CAM to visualize relevant MRI regions.
* Evaluating model calibration and prediction uncertainty.
* Performing external validation on independent MRI datasets.
* Investigating patient-level data splitting to reduce potential data leakage.

## Repository Structure

```text
brain-tumor-mri-classification/
│
├── README.md
├── LICENSE
│
├── images/
│   ├── exp1_B0_confusion_matrix.png
│   ├── exp1_B0_accuracy_curve.png
│   ├── exp1_B0_loss_curve.png
│   ├── exp2_B3_confusion_matrix.png
│   ├── exp2_B3_accuracy_curve.png
│   └── exp2_B3_loss_curve.png
│
├── notebooks/
│   ├── Experiment_1_EfficientNetB0.ipynb
│   └── Experiment_2_EfficientNetB3.ipynb
│
├── Experiment_1_EfficientNetB0/
│   ├── main_code.txt
│   └── evaluation.txt
│
└── Experiment_2_EfficientNetB3/
    ├── main_code.txt
    └── evaluation.txt
```

## Technologies Used

* Python
* TensorFlow / Keras
* EfficientNet
* NumPy
* Matplotlib
* Scikit-learn
* Google Colab
* KaggleHub

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

The dataset is provided by its original authors and is subject to its own terms of use.

## Author

**Mahsa Faramin**

Medical Doctor | Neuroscience Researcher

**Research Interests:**

* Medical Image Analysis
* Deep Learning
* Neuroimaging
* Computational Neuroscience

**GitHub:** [mahsa97-cs50](https://github.com/mahsa97-cs50)
