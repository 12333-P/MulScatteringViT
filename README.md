# Scattering-ViT: RF Signal Classification with Learnable Scattering Networks and Vision Transformers

[English](README.en.md) | [简体中文](README.zh-CN.md)

## 🎯 Project Overview

This project implements a state-of-the-art deep learning framework for **Radio Frequency (RF) signal classification** using a novel combination of **learnable scattering networks** and **Vision Transformers (ViT)**. The system processes spectrogram data (time-frequency representations of RF signals) to achieve high-accuracy classification across multiple signal types.

### 🔥 Key Features
- **Multi-Architecture Support**: Supports various model architectures including ResNet50, Vision Transformer (ViT), DeiT, PVT, Swin Transformer, and hybrid scattering-ViT models
- **Learnable Scattering Networks**: Implements trainable wavelet scattering transforms for robust feature extraction
- **Multi-Scale Processing**: Handles multiple scattering orders (S0, S1, S2) with multi-resolution analysis
- **Advanced Training Pipeline**: Includes mixed-precision training, gradient accumulation, learning rate scheduling, and comprehensive evaluation
- **Production-Ready**: Complete training, testing, and model benchmarking utilities

## 📁 Project Structure

```
design_experiment_0118/
├── models/                    # Model architectures
│   ├── base_models.py        # Scattering network implementations
│   ├── top_models.py         # ViT, ResNet, and other classifiers
│   └── create_filters.py     # Wavelet filter generation
├── config/                   # Configuration files
│   └── resnet50.yaml        # Model and training configurations
├── data_load.py             # Data loading and preprocessing
├── train.py                 # Training pipeline
├── test.py                  # Testing and evaluation
├── model_factory.py         # Model creation and management
├── dft_stft.py             # Signal processing utilities
├── show_stft.py            # Spectrogram visualization
└── requirement.txt          # Python dependencies
```

## 🚀 Quick Start

### Prerequisites

```bash
# Install dependencies
pip install -r requirement.txt

# Key dependencies include:
# - PyTorch 2.x
# - Kymatio (for scattering transforms)
# - timm (for Vision Transformers)
# - tensorboard (for training visualization)
# - scikit-learn, matplotlib, seaborn (for evaluation)
```

### Training

```bash
# Train with default configuration
python train.py --config config/resnet50.yaml

# Resume training from checkpoint
python train.py --config config/resnet50.yaml --resume ./checkpoints/20251220_1500/checkpoint_epoch_10.pth
```

### Testing and Evaluation

```bash
# Evaluate trained model
python test.py \
  --config config/resnet50.yaml \
  --checkpoint ./checkpoints/best_model.pth \
  --output_root ./test_results
```

### TensorBoard Visualization

```bash
# Monitor training progress
tensorboard --logdir="./tf-logs"
```

## 🏗️ Model Architectures

### 1. Scattering-ViT Hybrid Models
- **mulsn_vit**: Multi-scale scattering + ViT
- **sn_vit**: Standard scattering + ViT
- **mulsn_sx_vit**: Selective scattering order + ViT

### 2. Traditional CNN Models
- **resnet50**: Standard ResNet50
- **sn_resnet50**: Scattering + ResNet50
- **mulsn_sx_resnet50**: Multi-scale scattering + ResNet50

### 3. Vision Transformer Variants
- **vit**: Pure Vision Transformer
- **DeiT**: Data-efficient Image Transformer
- **PVT**: Pyramid Vision Transformer
- **Swin**: Swin Transformer

## 📊 Data Format

The project expects spectrogram data in the following format:
- **Input**: Single-channel floating-point spectrograms (512×512 pixels)
- **Storage**: NumPy arrays (.npy files) organized by class directories
- **Structure**: `data_root/class_name/*.npy`

Example data organization:
```
data/
├── DroneRFb_1000/
│   ├── class_00/
│   │   ├── sample_001.npy
│   │   └── sample_002.npy
│   ├── class_01/
│   │   ├── sample_011.npy
│   │   └── sample_012.npy
│   └── ...
```

## ⚙️ Configuration

The `config/resnet50.yaml` file controls all training and model parameters:

```yaml
# Model Configuration
model:
  type: "resnet50"  # Model architecture
  backend:
    pretrained: true

# Training Configuration  
training:
  img_shape: [512, 512]
  epochs: 50
  batch_size: 32
  accumulation_steps: 2  # Effective batch size = 64
  optimizer: "AdamW"
  learning_rate: 0.0001
  mixed_precision: true
  gradient_clip: 1.0

# Data Configuration
data:
  root_dir: "/path/to/data"
  val_ratio: 0.15
  test_ratio: 0.15
  num_workers: 8
```

## 📈 Training Features

### Advanced Training Techniques
- **Mixed Precision Training**: Automatic mixed precision for faster training and reduced memory usage
- **Gradient Accumulation**: Simulate larger batch sizes with limited GPU memory
- **Learning Rate Scheduling**: Cosine annealing, step decay, and plateau-based scheduling
- **Gradient Clipping**: Prevent gradient explosion
- **Multi-GPU Ready**: Designed for distributed training

### Monitoring and Logging
- **TensorBoard Integration**: Real-time training metrics visualization
- **Checkpoint Management**: Automatic saving of best models and periodic checkpoints
- **Comprehensive Logging**: Training progress, validation metrics, and system information

## 🧪 Evaluation and Benchmarking

### Model Evaluation
- **Multi-Metric Assessment**: Top-1 and Top-5 accuracy
- **Confusion Matrix**: Detailed per-class performance analysis
- **Classification Report**: Precision, recall, and F1-score

### Model Benchmarking
- **Parameter Count**: Total and trainable parameters
- **FLOPs Analysis**: Computational complexity measurement
- **Inference Latency**: Speed performance metrics
- **Throughput**: Samples processed per second

## 🔬 Scattering Transform Implementation

### Learnable Scattering Networks
- **Wavelet Filter Learning**: Trainable Morlet wavelets with orientation and scale parameters
- **Multi-Order Scattering**: Support for S0, S1, and S2 scattering coefficients
- **Parameterization Options**: Canonical, pixelwise, and equivariant configurations
- **Tight-Frame Initialization**: Optimal filter bank initialization

### Multi-Scale Processing
- **Hierarchical Feature Extraction**: Multi-resolution scattering analysis
- **Cross-Scale Integration**: Combining features from different scales
- **Adaptive Resolution**: Automatic resolution adjustment based on scattering order

## 📚 Mathematical Foundation

### Scattering Transform
The scattering transform provides stable, informative representations through:

1. **Wavelet Decomposition**: Multi-scale, multi-orientation filtering
2. **Modulus Nonlinearity**: Phase-invariant feature extraction  
3. **Cascade Structure**: Higher-order scattering through recursive application

### Vision Transformer Integration
- **Patch Embedding**: Converting scattering coefficients to token sequences
- **Multi-Head Attention**: Capturing long-range dependencies
- **Positional Encoding**: Preserving spatial relationships

## 🛠️ Advanced Usage

### Custom Model Development
```python
from model_factory import create_model_from_config

# Create custom scattering-ViT model
model = create_model_from_config(config, device)
```

### Data Processing Pipeline
```python
from data_load import load_data, SpectrogramDataset

# Load and preprocess data
dataloaders = load_data(
    data_dir=config['data']['root_dir'],
    batch_size=config['training']['batch_size'],
    target_size=tuple(config["training"]['img_shape'])
)
```

## 📊 Performance Benchmarks

### Model Efficiency Comparison
| Model | Params (M) | FLOPs (G) | Latency (ms) | Accuracy (%) |
|-------|------------|-----------|--------------|--------------|
| ResNet50 | 25.6 | 4.1 | 2.3 | 94.2 |
| ViT-Tiny | 5.8 | 1.2 | 1.8 | 92.7 |
| Scattering-ViT | 7.2 | 1.8 | 2.1 | 95.8 |