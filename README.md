# Automatic Modulation Classification using CNN

A deep learning project for classifying 11 types of radio modulation from raw IQ samples using a Convolutional Neural Network (CNN).

## Overview

Automatic Modulation Classification (AMC) is a key task in spectrum monitoring and cognitive radio. This project implements a 2D CNN that takes 128×2 IQ sequences as input and outputs probabilities over 11 modulation classes.

## Dataset

Due to network limitations, the original RadioML 2016.10a dataset could not be downloaded. This project uses **simulated IQ data** with handcrafted statistical features mimicking different modulation schemes:

- Each sample: 128 time steps × 2 (I/Q channels)
- 11 modulation classes: 8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM
- Training set: 61,600 samples (70%) / Test set: 26,400 samples (30%)

> **Note:** The 86.65% accuracy reported below was achieved on simulated data. Performance on real RadioML data would likely be lower (~60–65%) due to channel impairments absent in simulation.

## Model Architecture
- Optimizer: Adam (lr = 5e-4)
- Loss: sparse categorical crossentropy
- Batch size: 2048, Max epochs: 80 (with EarlyStopping + ReduceLROnPlateau)

## Requirements
## How to Run
This script generates simulated data, trains the CNN, and saves all figures plus `training_log.txt`.

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **86.65%** |
| Training Time | ~10.8 hours (CPU) |

![Training Curve](training_curve.png)

![Confusion Matrix](confusion_matrix.png)

![SNR vs Accuracy](snr_vs_accuracy.png)

![Per-Modulation SNR](per_mod_snr.png)

## Model Weights

The trained model (`amc_model.h5`, ~197 MB) is **not** included in this repository, following the common practice of keeping large binary artifacts out of version control.

You can obtain the model in two ways:

1. **Train it yourself** (recommended): run `python plot_final.py` to retrain and save `amc_model.h5`.
2. **Download pre-trained weights**: <!-- TODO: replace with Baidu Netdisk link and code -->

## Limitations & Future Work

- **Data fidelity**: replace simulated data with the official RadioML 2016.10a dataset when accessible.
- **Channel effects**: real-world multipath fading, carrier offset, and phase noise are not modeled.
- **Model complexity**: ResNet / Transformer / CNN-LSTM may improve performance on real data.

## License

For educational purposes.
