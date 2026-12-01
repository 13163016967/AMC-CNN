# Automatic Modulation Classification using CNN

A deep learning project that classifies 11 radio modulation types from raw IQ samples using a 2D Convolutional Neural Network (CNN).

## Overview

Automatic Modulation Classification (AMC) is a key task in spectrum monitoring and cognitive radio. This project implements a 2D CNN that takes 128x2 IQ sequences as input and outputs class probabilities over 11 modulation types.

## Dataset

Due to network limitations, the official RadioML 2016.10a dataset could not be downloaded for this work. The project uses **simulated IQ data** generated inside `plot_final.py`:

- Each sample: 128 time steps x 2 channels (I/Q)
- 11 modulation classes: 8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM
- 8,000 samples per class (88,000 total), split 70% train / 30% test
- Background noise: additive white Gaussian noise with a fixed sigma of 0.5

> **Important limitations of the simulation** (read before citing these results):
>
> 1. For several classes (BPSK, QPSK, 8PSK, PAM4, QAM16, QAM64), the whole 128-sample segment carries a single symbol / phase level, i.e. the waveform contains no symbol-rate transitions. The network therefore learns mostly per-class average levels rather than true modulation dynamics.
> 2. The SNR values used in the SNR-related figures are randomly assigned labels, not physical properties of the samples. The accuracy-vs-SNR curves are illustrative only and show no meaningful SNR trend.
> 3. No channel impairments (carrier frequency offset, phase noise, multipath fading) are modeled.

For calibration: published CNN baselines on the real RadioML 2016.10a dataset report roughly 60-65% overall accuracy when averaged over the full SNR range (-20 to +18 dB), which is a more meaningful reference point than the number below.

## Model Architecture

Input (128, 2) -> Reshape -> two Conv2D blocks -> Dense head:

| Layer | Configuration | Output shape | Params |
|---|---|---|---|
| Input | - | (128, 2) | - |
| Reshape | - | (128, 2, 1) | - |
| Conv2D | 256 filters, kernel (3, 2), ReLU, same padding | (128, 2, 256) | 1,792 |
| Dropout | rate 0.25 | - | - |
| Conv2D | 256 filters, kernel (3, 2), ReLU, same padding | (128, 2, 256) | 393,472 |
| Dropout | rate 0.25 | - | - |
| Flatten | - | (65536,) | - |
| Dense | 256 units, ReLU | (256,) | 16,777,472 |
| Dropout | rate 0.5 | - | - |
| Dense | 11 units, softmax | (11,) | 2,827 |

Total trainable parameters: 17,175,563 (~17.2M)

Training setup: Adam optimizer (lr = 5e-4), sparse categorical cross-entropy loss, batch size 2048, max 80 epochs with EarlyStopping (patience 15, restore best weights) and ReduceLROnPlateau (factor 0.5, patience 5); 20% of the training set is held out for validation.

## Requirements

- Python 3.9+ (newer versions recommended)
- TensorFlow 2.x
- NumPy, scikit-learn, matplotlib, seaborn

```bash
pip install "tensorflow>=2.10" numpy scikit-learn matplotlib seaborn
```

## How to Run

```bash
python plot_final.py
```

The script generates the simulated dataset, trains the CNN, evaluates on the held-out test set, and saves all outputs to the **user's Desktop folder** (see `MODEL_SAVE_PATH` / `LOG_PATH` at the top of the script):

- `amc_model.h5` - trained model (~197 MB, includes optimizer state)
- `training_curve.png`, `confusion_matrix.png`, `snr_vs_accuracy.png`, `per_mod_snr.png`
- `training_log.txt`

Note: nothing is written into the repository folder itself. On a CPU-only machine, training takes roughly 11 hours (44 epochs before early stopping).

## Results

| Metric | Value |
|---|---|
| Test accuracy | **86.65%** (simulated data) |
| Final train / val accuracy | 91.37% / 85.97% |
| Epochs trained | 44 (EarlyStopping) |
| Training time | ~10.8 hours (CPU) |

### Key observations from the confusion matrix

- Near-perfect classes: AM-DSB, AM-SSB, WBFM - the classes whose simulated waveforms are genuinely time-varying.
- High accuracy: BPSK, QPSK, PAM4 (all above 95%).
- Worst classes: 8PSK (~27% correct), heavily misclassified as QPSK; CPFSK and GFSK are strongly confused with each other (their simulated generators are nearly identical single-tone signals); QAM64 reaches only ~80%.

These confusion patterns are consistent with the simulation limitations described above: classes that differ mainly in average level are trivially separable, while genuinely similar waveforms get confused.

### Figures

![Training and validation curves](training_curve.png)

![Confusion matrix](confusion_matrix.png)

![Accuracy vs SNR (illustrative, random SNR labels)](snr_vs_accuracy.png)

![Per-modulation accuracy vs SNR (illustrative, random SNR labels)](per_mod_snr.png)

## Model Weights

The trained model (`amc_model.h5`, ~197 MB) is intentionally not included in this repository, following the common practice of keeping large binary artifacts out of version control. To obtain it:

1. **Train it yourself** (recommended): run `python plot_final.py`; the model is saved to the Desktop as `amc_model.h5`.
2. **Pre-trained weights**: not hosted at the moment; open an issue if you need them.

## Limitations & Future Work

- **Data fidelity**: replace the simulated data with the official RadioML 2016.10a dataset when accessible (available via public mirrors such as Kaggle or HuggingFace).
- **Simulation realism**: generate per-symbol sequences (e.g. 16 symbols x 8 samples per symbol), assign a target SNR per sample across the -20 to +18 dB range, add a Gaussian shaping filter to GFSK, and include small carrier/phase offsets so that accuracy-vs-SNR curves become physically meaningful.
- **Channel effects**: real-world multipath fading, carrier offset, and phase noise are not modeled.
- **Model efficiency**: the current 17.2M-parameter CNN is oversized for this task; a compact CNN (64 filters) or a ResNet / CNN-LSTM design would likely match its accuracy at a fraction of the training cost.

## References

- T. J. O'Shea and N. West, "Radio Machine Learning Dataset Generation with GNU Radio," IEEE International Symposium on Dynamic Spectrum Access Networks (DySPAN), 2016. (The RadioML 2016.10a dataset paper.)

## License

Released for educational and portfolio purposes.


