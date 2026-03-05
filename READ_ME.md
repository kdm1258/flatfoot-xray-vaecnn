# Automated Flatfoot Detection using CNN-VAE

## Overview

This project explores reconstruction-based anomaly detection for flatfoot diagnosis using weight-bearing X-ray images.

A CNN-VAE model is trained to reconstruct normal foot structures. Abnormal foot morphology (flatfoot) is detected by analyzing reconstruction errors.

This work investigates whether deep generative models can capture structural changes in the foot arch from radiographic images.

## Method

The proposed pipeline includes:

- CNN-based Variational Autoencoder (VAE)
- Reconstruction error based anomaly detection
- AUROC evaluation for classification performance
- Visualization of reconstructed X-ray images

## Experiments

Key experimental components:

- CNN-VAE architecture design
- Reconstruction loss analysis
- AUROC evaluation
- Robustness experiments under dataset variations

## Results

Example reconstruction results:

![Reconstruction Example](results/reconstruction_examples.png)

## Paper

This work is currently under review (minor revision) in a Korean computer science journal.

## Code Structure

notebooks/
flatfoot_vae_experiment.ipynb

results/
reconstruction_examples.png

## Author

Dongmin Kang