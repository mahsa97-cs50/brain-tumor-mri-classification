# Brain Tumor MRI Classification Using Deep Learning

A comparative deep learning project for multi-class brain tumor classification using MRI images. This project investigates transfer learning and fine-tuning strategies with EfficientNet architectures to distinguish between glioma, meningioma, pituitary tumors, and non-tumor cases.

## Overview

Brain tumor classification from Magnetic Resonance Imaging (MRI) plays an important role in medical image analysis. Deep learning approaches offer the potential to identify complex imaging patterns and support the development of automated image classification systems.

This project implements and compares three experiments based on ImageNet-pretrained EfficientNet architectures.

The primary objective is to evaluate the performance of different transfer learning configurations and investigate how architectural and training strategy modifications affect multi-class classification performance.

Three experiments were conducted:

* **Experiment 1:** EfficientNetB0 – Initial Model. It established a baseline for transfer learning performance in multi-class brain tumor MRI classification and identified class-specific limitations (mainly glioma and meningioma recall) that motivated further optimization.
* **Experiment 2:** EfficientNetB3 – Improved Model. It explored a higher-capacity EfficientNet architecture and a refined training configuration, substantially improving overall classification performance.
* **Experiment 3:** EfficientNetB3 with Focal Loss – Glioma-Focused Optimization

Experiment 2 achieved a test accuracy of **92.44%**, compared with **85.56%** in Experiment 1. Experiment 3 then targeted the main remaining weakness, the low recall of the glioma class, using a categorical focal loss with class-specific alpha weighting and a validation-based probability scaling analysis (see [Experiment 3](#experiment-3-glioma-focused-optimization-using-efficientnetb3-and-focal-loss)).

| Experiment | Architecture | Main Method | Main Objective |
|---|---|---|---|
| Experiment 1 | EfficientNetB0 | Transfer learning + fine-tuning | Baseline classification |
| Experiment 2 | EfficientNetB3 | Transfer learning + fine-tuning | Improved classification performance |
| Experiment 3 | EfficientNetB3 | Focal loss + probability scaling analysis | Glioma-focused optimization |

## Key Features

### Deep Learning Architectures

* EfficientNetB0 and EfficientNetB3 backbones
* ImageNet-pretrained weights
* Transfer learning and fine-tuning
* Custom classification heads for four-class prediction
* Categorical focal loss with a class-specific alpha for glioma (Experiment 3)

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
* Validation-based analysis of the glioma sensitivity–precision trade-off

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

All three experiments used EfficientNet architectures initialized with ImageNet-pretrained weights.

The original classification layers were replaced with custom classification heads designed for four-class prediction.

### 3. Fine-Tuning

After the initial training stage, selected layers of the pretrained backbone were unfrozen to allow further adaptation to MRI image features.

Batch normalization layers were kept frozen during fine-tuning in Experiments 2 and 3 to support more stable training.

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

**Experiment 3 – EfficientNetB3 with Focal Loss**

* Input size: 300 × 300
* Batch size: 16
* Global Average Pooling
* Batch Normalization
* Dropout (0.35)
* Dense layer with 256 units
* Additional Batch Normalization
* Dropout (0.30)
* Softmax output layer

### 5. Training Strategy

All three experiments followed a two-stage training strategy:

**Stage 1 – Feature Extraction**

The pretrained backbone was frozen while the custom classification head was trained.

**Stage 2 – Fine-Tuning**

Selected backbone layers were unfrozen and trained with a lower learning rate to adapt pretrained features to the target dataset.

Early stopping, learning rate scheduling, and model checkpointing were used to manage training and preserve selected model weights.

## Experimental Setup

The three experiments used different architectural and optimization configurations.

| Configuration | Experiment 1 | Experiment 2 | Experiment 3 |
|---|---|---|---|
| Architecture | EfficientNetB0 | EfficientNetB3 | EfficientNetB3 |
| Input Size | 224 × 224 | 300 × 300 | 300 × 300 |
| Batch Size | 32 | 16 | 16 |
| Initial Learning Rate | 1e-3 | 3e-4 | 3e-4 |
| Loss | Categorical cross-entropy | Cross-entropy, label smoothing 0.03 | Categorical focal loss (γ = 2, α<sub>glioma</sub> = 1.25) |
| Fine-Tuned Layers | Last 30 layers | Last 60 layers | Last 60 layers |
| Batch Normalization During Fine-Tuning | Not specifically frozen | Frozen | Frozen |
| Fine-Tuning Learning Rate | – | – | 1e-5 |
| Best Model Selection | Early stopping weights | Best checkpoint loaded | Best validation-loss weights (early stopping) |
| Optimizer | Adam | Adam | Adam |

> **Note:** Since multiple architectural and training configurations changed between experiments, the observed performance differences cannot be attributed to a single factor (for example, the EfficientNetB3 architecture in Experiment 2, or focal loss in Experiment 3).

## Results

All test-set results are reported using the default argmax classification strategy unless explicitly stated otherwise. Validation-based probability scaling results are reported separately and should not be interpreted as independent test performance.

### 1. Overall Model Performance

Experiment 2 achieved higher performance than Experiment 1 across all reported evaluation metrics. Experiment 3 results are reported in a separate section below.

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

## Experiment 3: Glioma-Focused Optimization Using EfficientNetB3 and Focal Loss

### Research Objective

In the first two experiments, glioma was the most challenging class: its recall remained below 0.80 even though its precision was high. The third experiment investigated whether a glioma-focused optimization strategy could improve glioma detection sensitivity without a large loss in overall performance.

### Methodology

* **Backbone:** ImageNet-pretrained EfficientNetB3, input size 300 × 300, batch size 16.
* **Loss:** Categorical focal loss with γ = 2. A higher alpha value (1.25) was assigned to glioma; the other classes used alpha = 1.0. No additional class weights were applied.
* **Training:** Two stages. Stage 1 trained the classification head with a frozen backbone (learning rate 3e-4). Stage 2 fine-tuned the last 60 layers with Batch Normalization frozen (learning rate 1e-5).
* **Model selection:** Best weights according to validation loss (best epoch 15 in Stage 1; best epoch 11 in Stage 2, validation loss 0.0456).
* **Probability scaling analysis:** After training, the predicted glioma probability was multiplied by a scaling factor and renormalized before taking the argmax. The factor was explored on the validation set only (range 1.0–3.0, step 0.05), and 1.55 was selected as the operating point.

### Test Set Results: Default Argmax Classification

Without probability scaling:

| Evaluation Metric | Result |
|---|---|
| Test Accuracy | 92.81% |
| Macro Precision | 0.9309 |
| Macro Recall | 0.9281 |
| Macro F1-score | 0.9264 |
| Macro ROC-AUC | 0.9827 |
| Glioma Precision | 0.9691 |
| Glioma Recall | 0.7850 |

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Glioma | 0.9691 | 0.7850 | 0.8674 |
| Meningioma | 0.8631 | 0.9300 | 0.8953 |
| No Tumor | 0.9390 | 1.0000 | 0.9685 |
| Pituitary | 0.9523 | 0.9975 | 0.9744 |

![Experiment 3 Confusion Matrix (Test, default argmax)](images/exp3_glioma_confusion_matrix.png)

### Comparison with Experiment 2

| Metric | Experiment 2 (EfficientNetB3) | Experiment 3 (Focal Loss) |
|---|---|---|
| Accuracy | 92.44% | 92.81% |
| Macro Precision | 0.9264 | 0.9309 |
| Macro Recall | 0.9244 | 0.9281 |
| Macro F1-score | 0.9227 | 0.9264 |
| Macro ROC-AUC | 0.9852 | 0.9827 |
| Glioma Precision | 0.9666 | 0.9691 |
| Glioma Recall | 0.7950 | 0.7850 |

Overall performance was comparable. Experiment 3 reached slightly higher accuracy and macro F1-score, but glioma recall with default argmax classification did not improve (0.7950 to 0.7850). Therefore, the focal loss configuration alone did not increase glioma sensitivity.

### Validation-Based Glioma Probability Scaling

To examine the sensitivity–precision trade-off, a glioma probability multiplier of **1.55** was evaluated on the validation set (840 images):

| Validation Metric (multiplier 1.55) | Result |
|---|---|
| Accuracy | 95.12% |
| Macro Precision | 0.9516 |
| Macro Recall | 0.9512 |
| Macro F1-score | 0.9496 |
| Glioma Precision | 0.8853 |
| Glioma Recall | 1.0000 |
| Glioma F1-score | 0.9392 |

All 193 validation glioma images were classified correctly at this operating point. This came at the cost of glioma precision: 20 meningioma, 4 no-tumor, and 1 pituitary image were predicted as glioma.

![Experiment 3 Validation Confusion Matrix (multiplier 1.55)](images/exp3_validation_confusion_matrix.png)

> **Important:** The 100% glioma recall is a **validation** result at a threshold selected on the same validation set. It is not an independent test result. The 1.55 multiplier was **not** evaluated on the test set, and these validation numbers should not be compared directly with the test results above.

### Training Performance

![Experiment 3 Accuracy Curve](images/exp3_glioma_accuracy_curve.png)

![Experiment 3 Loss Curve](images/exp3_glioma_loss_curve.png)

> The Experiment 3 curves were regenerated from the per-epoch values in the saved training log because the original history plots were not exported.

### Key Contributions of Experiment 3

* Identified a persistent class-specific sensitivity limitation in glioma classification.
* Implemented a targeted focal loss configuration with a glioma-specific alpha.
* Evaluated whether targeted loss optimization translated into improved glioma recall (it did not, with default argmax classification).
* Investigated validation-based probability scaling to characterize the sensitivity–precision trade-off.
* Distinguished model-level performance from post-training operating-point adjustments.

## Limitations

* The experiments were conducted using a publicly available MRI dataset and do not establish clinical diagnostic performance.
* The observed results may depend on the dataset composition and splitting strategy.
* Potential patient-level overlap or near-duplicate images across data splits has not yet been independently investigated.
* Multiple training configurations changed between experiments; therefore, the individual contribution of each modification cannot be isolated.
* The models have not undergone external validation using an independent clinical dataset.
* Class-wise performance differences indicate that further optimization is needed, particularly for glioma classification.
* The test set was evaluated in all three experiments, so the comparisons are exploratory and the test set is not an untouched final evaluation.
* The glioma probability multiplier (1.55) was selected on the validation set and was not evaluated on the test set; the reported 100% glioma recall applies to validation only.
* Settings differed between Experiments 2 and 3, so differences between them cannot be attributed to focal loss alone.
* Validation accuracy (about 0.96) was higher than test accuracy (about 0.92–0.93). This difference may reflect differences in sample difficulty, dataset composition, or other sources of evaluation variability. Patient-level overlap and near-duplicate images have not yet been investigated.
* This project is intended for research and educational purposes and is not a clinically validated diagnostic system.

## Future Work

Potential directions for further development include:

* Evaluating the selected glioma operating point on a held-out test set that was not used for model or threshold selection.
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
│   ├── exp2_B3_loss_curve.png
│   ├── exp3_glioma_confusion_matrix.png
│   ├── exp3_glioma_accuracy_curve.png
│   ├── exp3_glioma_loss_curve.png
│   └── exp3_validation_confusion_matrix.png
│
├── notebooks/
│   ├── Experiment_1_EfficientNetB0.ipynb
│   ├── Experiment_2_EfficientNetB3.ipynb
│   └── Experiment_3_Glioma_Optimization.ipynb
│
├── Experiment_1_EfficientNetB0/
│   ├── main_code.txt
│   └── evaluation.txt
│
├── Experiment_2_EfficientNetB3/
│   ├── main_code.txt
│   └── evaluation.txt
│
└── Experiment_3_Glioma_Optimization/
    ├── main_code.txt
    ├── evaluation.txt
    └── experiment3_metrics.json
```

## Technologies Used

* Python
* TensorFlow / Keras
* EfficientNet
* NumPy
* Pandas
* Seaborn
* Matplotlib
* Scikit-learn
* Google Colab
* KaggleHub

## Dataset Attribution

* **Dataset:** Brain Tumor MRI Dataset, shared on Kaggle by Masoud Nickparvar.
* **Source:** [https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
* **Origin:** According to the dataset description, it combines images from three earlier public datasets (figshare, SARTAJ and Br35H).
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), as specified on the original Kaggle dataset page.
* The images are not included in this repository. They were downloaded with KaggleHub when the notebooks were run.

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
