# PHYS 41 Final Project — Majorana Demonstrator Waveform Analysis

## Overview

This project builds deep learning models to analyze waveform data from the **Majorana Demonstrator**, a high-purity germanium (HPGe) detector experiment searching for **neutrinoless double-beta decay** in Ge-76. The two core tasks are:

1. **Label Classification** — Binary classification distinguishing signal events (neutrinoless double-beta decay candidates) from background/noise, evaluated by ROC AUC.
2. **Energy Regression** — Predicting the deposited energy (0–4000 keV) from each waveform, evaluated by histogram cosine similarity against the true energy spectrum.

## Notebook Evolution

The project progressed through three notebook iterations, each refining the preprocessing, model architecture, and training strategy.

### `PHYS41_FinalProject.ipynb` — Initial Baseline

- **Preprocessing**: Minimal pipeline — global clipping (8 × std), baseline subtraction (mean of first 5%), MAD-based normalization, clipping to [-8, 8]. Augmentation limited to small Gaussian noise, slight scaling, and random temporal shifts.
- **Models**: Multiple candidate architectures explored (`LabelNetwork_A/B`, `EnergyNetwork_A/B/C/D`). Architectures are relatively standard 1D-CNNs with residual blocks and GroupNorm.
- **Training**: BCELoss for classification, SmoothL1Loss (beta=50) for energy. AdamW optimizer.
- **Served as** the exploratory notebook for testing different architectures and establishing baseline performance.

### `PHYS41_FinalProject_1.ipynb` — Architecture Upgrade

- **Preprocessing**: Same baseline pipeline as the original, but the feature vector grows to **1610 dimensions** (320 samples × 5 channels + 10 scalar physics features).
  - 5-channel construction: amplitude-normalized ROI, peak-normalized ROI, first derivative, positive derivative, short-energy (moving-average of squared signal).
  - 10 scalar features: log peak amplitude, log peak scale, log baseline RMS, early area, total area, short energy peak, rise span, width at 50% max, decay ratio, prompt fraction.
- **Models**: Introduced `LabelNetwork` / `EnergyNetwork` with:
  - **Multi-scale stem** (parallel 3/7/15-kernel convolutions) + separate edge branch.
  - **Squeeze-and-Excitation (SE) residual blocks** with dilated convolutions.
  - **4-way pooling head**: adaptive avg, adaptive max, learned attention pooling, and GeM (generalized mean) pooling.
  - **Energy bucket strategy** (45 non-uniform buckets) for the regression head — predicts a soft histogram over buckets plus a within-bucket residual.
- **Results**: Classification AUC reached **0.9998** after 30 epochs — a major jump from the baseline.

### `PHYS41_FinalProject_2.ipynb` — Final Version (Primary Deliverable)

Builds on `_1` with deeper preprocessing, richer features, larger models, and more sophisticated loss functions.

---

## Data Preprocessing (Final Version — `_2`)

Each raw waveform has **3800 time samples**. The `NeutrinoDataset.__getitem__()` pipeline transforms it as follows:

| Step | Description |
|------|-------------|
| **Crop** | Extract a 480-sample window around the detected pulse onset |
| **Time-shift augmentation** | Random ±8 sample shift (training only) |
| **Baseline subtraction** | Subtract median of first 256 samples |
| **Noise augmentation** | 40% chance of adding Gaussian noise (sigma = 0.08 × baseline RMS) |
| **Amplitude scaling** | 30% chance of scaling by a factor in [0.92, 1.08] |
| **Smoothing** | 7-sample moving-average convolution |
| **Derivative computation** | First derivative + positive-clipped derivative |
| **Onset detection** | Locate the maximum rising edge, backtrack to threshold |

### 5-Channel Feature Tensor (480 samples each)

| Channel | Content | Normalization / Clip Range |
|---------|---------|---------------------------|
| ch0 | ROI waveform | / 1024, clipped [-6, 8] |
| ch1 | ROI waveform | / peak amplitude, clipped [-5, 5] |
| ch2 | First derivative | / edge scale, clipped [-8, 8] |
| ch3 | Positive derivative | / edge scale, clipped [0, 8] |
| ch4 | Short energy (squared moving avg) | clipped [0, 8] |

### 13 Scalar Physics Features

Early area, total area, short energy peak, rise span, width at 50% max, decay ratio, prompt fraction, A/E discriminator, multi-site ratio, and additional full-waveform discriminators.

### Downsampled Full Waveform

A 190-sample downsampled version of the full waveform is also fed to the classification model to capture tail/DCR (delayed charge recovery) information.

### Frequency-Aware Resampling

During energy training, rare energy bins and specific spectral peaks (200–300 keV, 500–900 keV, 2550–2665 keV, 727 keV, 860 keV) receive higher sampling weights.

---

## Model Architectures (Final Version — `_2`)

### LabelNetwork — Binary Classification (409K parameters)

A **dual-resolution 1D-CNN** with three parallel input paths:

```
Path 1: High-res crop (5ch × 480)
  └─ Conv stem (5→48, k=15) → 3 ResBlocks (48→64→96→128, stride=2 each)
     └─ Adaptive avg+max pool → 256 features

Path 2: Low-res full waveform (1ch × 190)
  └─ Conv stem (1→24, k=11) → 2 ResBlocks (24→32→48, stride=2 each)
     └─ Adaptive avg+max pool → 96 features

Path 3: Scalar features (13)
  └─ LayerNorm → FC(13→48) → SiLU → FC(48→48) → SiLU → 48 features

Fusion Head (256+96+48 = 400):
  └─ FC(400→128) → SiLU → Dropout(0.2)
  └─ FC(128→64) → SiLU → Dropout(0.15)
  └─ FC(64→1) → classification output
  └─ FC(64→1) → auxiliary energy output (multi-task)
```

### EnergyNetwork — Energy Regression (6.7M parameters)

A **multi-scale 1D-CNN** with SE attention and bucket-based prediction:

```
Multi-Scale Stem (5ch input):
  └─ 3 parallel convs (k=5, k=11, k=21) → 32ch each → concat → mix to 112ch

Edge Branch (3ch from derivative channels):
  └─ 2 parallel convs (k=7, k=15) → 24ch each → mix to 48ch

Backbone (160ch combined):
  └─ 5 ResidualSE Blocks (160→192→256→320→384→384)
     with stride=[1,2,2,2,1] and dilation=[1,1,2,2,3]

4-Way Pooling on 384 features:
  └─ Adaptive avg + Adaptive max + Attention pool + GeM pool

Scalar Branch (13 features):
  └─ LayerNorm → FC(13→64) → SiLU → FC(64→64)

Shared Head (384×4 + 64 = 1600):
  └─ FC(1600→384) → SiLU → Dropout(0.1) → FC(384→192) → SiLU

Dual Output:
  └─ Bucket logits: FC(192→51) → softmax → weighted sum with bucket centers
  └─ Residual: FC(192→1) → tanh × (0.45 × bucket_width)
  └─ Final energy = base_energy + residual, clamped [0, 4000]
```

Key architectural features:
- **Squeeze-and-Excitation (SE) blocks** learn channel importance via global avg pool → FC → sigmoid gating.
- **GeM pooling** uses a learnable exponent *p* for generalized mean pooling.
- **Attention pooling** learns softmax weights over the time dimension.
- **Bucket + residual** strategy: 51 non-uniform energy buckets capture the coarse energy range; a learned residual refines within each bucket.

---

## Loss Functions (Final Version — `_2`)

### BCEAUCLoss (Classification)

| Component | Weight | Description |
|-----------|--------|-------------|
| BCE with logits | — | Standard binary cross-entropy with class-balanced pos_weight |
| Focal loss | 0.10 | Downweights easy examples (gamma=1.5) |
| Pairwise ranking loss | 0.40 | Directly optimizes AUC by enforcing positive > negative logit margin |
| Auxiliary energy loss | 0.15 | Smooth L1 on log-transformed energy (multi-task regularizer) |

### DistributionAwareLoss (Energy Regression)

| Component | Weight | Description |
|-----------|--------|-------------|
| Log-space smooth L1 | — | Primary regression loss on log(1+E) |
| Relative error | — | Normalized by target energy |
| Global histogram matching | 0.12 | Cosine similarity of predicted vs true energy histograms |
| High-energy histogram | 0.16 | Distribution matching for E > 2000 keV |
| Peak-specific histograms | 0.18–0.20 | Dedicated matching for 2610, 727, 860 keV gamma lines |
| Bucket cross-entropy | 0.45 | Auxiliary loss on energy bucket classification |

Sample weighting upweights rare high-energy events and known spectral peaks (Bi-214, Tl-208, etc.).

---

## Training Configuration

| | Classification | Energy Regression |
|---|---|---|
| **Epochs** | 100 | 150 |
| **Batch size** | 128 | 128 |
| **Learning rate** | 5e-4 | 1.25e-4 |
| **Optimizer** | AdamW (betas=0.9/0.99, wd=1e-3) | AdamW (betas=0.9/0.99, wd=1e-4) |
| **LR schedule** | Cosine annealing | Cosine annealing |
| **Validation** | Every 5 epochs (AUC) | Every 5 epochs (histogram cosine sim) |
| **Best result** | AUC = 0.9415 | Cosine sim ~ 0.61–0.70+ |

---

## Inference & Submission

The final hackathon predictions use **Test-Time Augmentation (TTA)**:
- 1 clean forward pass + 4 augmented passes (5 total)
- Weighted ensemble: clean weight = 2.0, augmented weight = 1.0 each
- Output: `hackathon_result.npy` with shape `(2, 65000)` — row 0 is classification scores, row 1 is energy predictions

---

## Project Structure

```
PHYS41_FinalProject/
├── PHYS41_FinalProject.ipynb       # v0 — baseline exploration
├── PHYS41_FinalProject_1.ipynb     # v1 — multi-scale architecture + SE blocks
├── PHYS41_FinalProject_2.ipynb     # v2 — final version (primary deliverable)
├── label_network_vnext_best.pt     # Best classification model checkpoint
├── energy_network_vnext_best.pt    # Best energy regression model checkpoint
├── hackathon_result.npy            # Final submission predictions
├── hackathon_result_*.npy          # Intermediate submission attempts
└── README.md
```

## Requirements

- Python 3.x
- PyTorch
- NumPy
- scikit-learn (for ROC AUC evaluation)
- matplotlib (for visualization)
