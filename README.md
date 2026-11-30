# Automatic Modulation Classification using CNN

A deep learning project for classifying 11 types of radio modulation from raw IQ samples using a Convolutional Neural Network (CNN).

## Overview

Automatic Modulation Classification (AMC) is a key task in spectrum monitoring and cognitive radio. This project implements a 2D CNN that takes 128×2 IQ sequences as input and outputs probabilities over 11 modulation classes.

## Dataset

Due to network limitations, the original RadioML 2016.10a dataset could not be downloaded. This project uses **simulated IQ data** with handcrafted statistical features mimicking different modulation schemes:

- Each sample: 128 time steps × 2 (I/Q channels)
- 11 modulation classes: 8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM
- Training set: 61,600 samples (70%) / Test set: 26,400 samples (30%)

> **Note:** The 87% accuracy reported below was achieved on simulated data. Performance on real RadioML data would likely be lower (~60–65%) due to channel impairments absent in simulation.

## Model Architecture