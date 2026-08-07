# Automated Flatfoot Detection using CNN-VAE & Error Map Analysis

## Overview
This project explores a reconstruction-based anomaly detection approach for flatfoot diagnosis using weight-bearing X-ray images. 

While traditional diagnostic methods rely on manual angle measurements, this work investigates whether deep generative models can automatically capture structural changes in the foot arch from radiographic images. A CNN-based Variational Autoencoder (VAE) is first trained to reconstruct normal foot structures. Abnormal foot morphology (flatfoot) is then detected and classified by analyzing the multi-channel reconstruction errors (e.g., Reconstruction, SSIM, Residual maps).

## Key Features & Pipeline
1. **CNN-VAE Anomaly Detection:** Utilizes a CNN-VAE to reconstruct X-ray images and compute structural deviations.
2. **Multi-Map CNN Classification:** Trains a custom CNN (`SimpleFootCNN`) on stacked VAE error maps to accurately classify Normal vs. Flatfoot cases.
3. **Interpretability (Grad-CAM):** Mass-generates Grad-CAM heatmaps to visually verify which anatomical regions the model focuses on, ensuring clinical relevance and transparency.
4. **Robustness & Evaluation:** Incorporates rigorous evaluation metrics (Accuracy, F1-score, Confusion Matrix) and handles class-imbalance using `WeightedRandomSampler`.

## Repository Structure
The codebase has been highly modularized for scalability and reproducibility:

```text
Flatfoot-Detection-CNN-VAE/
 |-- data/                    # Directory for VAE_result maps (Train/Valid/Test)
 |-- experiments/             # Directory for saved model weights (e.g., best_model.pth)
 |-- results/                 # Directory for evaluation outputs and Grad-CAM heatmaps
 |-- dataset_multimap.py      # Custom PyTorch Dataset for loading multi-channel VAE maps with augmentations
 |-- model_cnn.py             # SimpleFootCNN architecture definition
 |-- train_utils.py           # Training utilities including EarlyStopping criteria
 |-- 1_train_cnn.ipynb        # Model training and validation loop with class-weight balancing
 |-- 2_evaluate_model.ipynb   # Performance evaluation (Loss, Accuracy, Confusion Matrix)
 |-- 3_gradcam_analysis.ipynb # Mass generation of Grad-CAM heatmaps for interpretability
 |-- README.md
```

## Getting Started
- Prerequisites
- Python 3.8+
- PyTorch & Torchvision
- scikit-learn, matplotlib, seaborn, PIL
- pytorch-grad-cam (pip install grad-cam)

## Running the Pipeline
1. Data Preparation: Ensure your VAE generated maps are organized in ./data/VAE_result/ separated by Train, Valid, and Test, containing class subfolders (Normal, FlatFoot).

2. Training: Run 1_train_cnn.ipynb to train the classifier. The best weights will be saved automatically via Early Stopping.

3. Evaluation: Use 2_evaluate_model.ipynb to generate classification reports and confusion matrices on the Test set.

4. Analysis: Run 3_gradcam_analysis.ipynb to generate overlaid heatmaps for visual inspection.

## Results & Visualizations
- Detailed reconstruction loss analysis and classification performance metrics are conducted to measure model efficacy.
- Robustness experiments validate the model under varying dataset conditions.

(Example reconstruction and Grad-CAM results can be found in the results/ directory.)

## Publication
This work is currently under review (minor revision) in a Korean computer science journal.

## Author
Dongmin Kang
