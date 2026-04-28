# SAEHAT

**Spatial Coordinate-Aware EEG-based Seizure Prediction with Attention Tokenization**

This repository contains the core neural network architecture and preprocessing utilities for multi-channel EEG-based seizure prediction, as described in our recent work on spatial-aware attention mechanisms for epilepsy monitoring.

## Overview

SAEHAT is a PyTorch-based framework that combines:
- **Channel-wise morphology tokenization** from S-transform spectrograms
- **RBF-based spatial encoding** of electrode coordinates
- **Linear attention mechanisms** for efficient multi-head interaction
- **Spatial aggregation** with learned channel weights for interpretability

The model is designed to work with scalp EEG data and produces both classification logits and a spatial center-of-gravity visualization for clinical interpretability.

## Core Modules

### `net_att.py`
Main model architecture with the following components:
- `SAEHATNet`: Full model combining tokenizer, spatial encoding, and attention
- `LinearAttention`: Efficient attention mechanism using kernel tricks
- `SpatialAggregator`: Channel-wise weighted aggregation with spatial constraints
- `RbfSpatialEncoding`: Radial basis function encoding of 3D electrode positions

### `tokenizer.py`
Multi-scale morphology-aware tokenization:
- `MorphologyTokenizer`: Dual-branch feature extraction (small 3×3 and large 15×9 kernels)
- `DeformConv2d`: Deformable convolution for adaptive receptive fields
- Adaptive pooling and frequency projection to unified output shape [B, C, 32, 64]

### `postprocess.py`
Alarm post-processing utilities:
- `rolling_alarm()`: Temporal smoothing with hold time logic
- `lif_filter()`: Leaky integrate-and-fire dynamics for hysteresis-based thresholding
- Configurable decision thresholds and state parameters

### `preprocess_chbmit.py` / `preprocess_siena.py`
CUDA-accelerated S-transform preprocessing:
- Cached FFT-based Stockwell transform (30-point frequency grid, 1–48 Hz)
- Batch processing on GPU for efficiency
- EDF file handling with automatic channel standardization
- Lazy loading to manage long recordings without OOM

## Installation

```bash
pip install torch torchvision torchaudio
pip install mne pandas numpy scipy scikit-learn matplotlib
```

For GPU acceleration with CUDA S-transform:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

```python
import torch
from SAEHAT import SAEHATNet

# Define model
num_channels = 22  # Standard scalp EEG
embed_dim = 128
model = SAEHATNet(
    num_channels=num_channels,
    embed_dim=embed_dim,
    num_heads=8,
    num_layers=6,
    num_classes=2,  # Binary: preictal vs inter-ictal
    use_conv_stem=True
)

# Forward pass
batch_size = 4
x = torch.randn(batch_size, num_channels, 30, 1280)  # S-transform spectrograms
electrode_coords = torch.randn(num_channels, 3)  # 3D electrode positions

logits, spatial_center, channel_weights = model(x, electrode_coords)
print(f"Predictions: {logits.shape}")
print(f"Spatial readout: {spatial_center.shape}")
print(f"Channel attention: {channel_weights.shape}")
```

## Model Inputs

- **x**: `[B, C, 30, 1280]` — S-transform time-frequency representation  
  - B: batch size
  - C: number of EEG channels (typically 22 for CHB-MIT/Siena)
  - 30: frequency bins (1–48 Hz with adaptive spacing)
  - 1280: time steps (5 seconds at 256 Hz)

- **electrode_coords**: `[C, 3]` — 3D spatial coordinates of electrode positions  
  - Can be derived from standard 10–20 or custom montage definitions

## Model Outputs

- **logits**: `[B, num_classes]` — Classification predictions
- **spatial_center**: `[B, 3]` — Weighted electrode center-of-gravity (interpretability)
- **channel_weights**: `[B, C]` — Per-channel attention weights

## Post-Processing

```python
from SAEHAT import rolling_alarm, lif_filter
import numpy as np

# Raw model predictions
probs = model_output.softmax(dim=1)[:, 1].detach().numpy()

# Method 1: Rolling window with hold time
smoothed, alarms_roll = rolling_alarm(
    probs, 
    threshold=0.5, 
    smooth_window=3, 
    hold_slices=9
)

# Method 2: LIF-based hysteresis
membrane, alarms_lif = lif_filter(
    probs,
    th_high=0.55,
    th_low=0.45,
    leak=0.96,
    fire_level=4.0,
    reset_level=2.0
)
```

## License

This project is released under the MIT License. See LICENSE file for details.

## Disclaimer

This repository contains research code for scientific purposes. The models and utilities are provided as-is without guarantees of clinical utility. Use in clinical settings requires proper validation and regulatory approval.

## Contact

For questions or issues, please open an issue on the GitHub repository.
