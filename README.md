# Industrial Robotic Arm Object Detection System

A complete machine learning pipeline for detecting industrial robotic arms in images using deep learning and computer vision. The system includes automated image preprocessing, a custom CNN architecture, and a web-based interface for real-time predictions.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Performance Metrics](#performance-metrics)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## Overview

This project implements an end-to-end machine learning pipeline for detecting industrial robotic arms in images. The system includes:

1. **Data Collection**: Curated dataset of 171 real + 150 synthetic robotic arm images
2. **Annotation**: COCO format annotations with 723 bounding boxes total
3. **Model Training**: Custom 5-block CNN architecture with PyTorch
4. **Web Interface**: Streamlit dashboard with real-time prediction demo
5. **Evaluation**: Comprehensive metrics and performance analysis

## Features

- ✅ **COCO Format Support**: Industry-standard annotation format with validation
- ✅ **PyTorch Integration**: Custom Dataset class with multi-worker data loading
- ✅ **Custom CNN Architecture**: 5-block convolutional neural network (5.1M parameters)
- ✅ **Advanced Training**: Combined loss function (MSE + IoU + BCE), learning rate scheduling, early stopping
- ✅ **Experiment Tracking**: Weights & Biases integration for reproducible experiments
- ✅ **Web Interface**: Streamlit dashboard with 3 interactive pages
- ✅ **Live Predictions**: Real-time object detection with image upload
- ✅ **Reproducibility**: Fixed random seeds, logged configurations, deterministic training
- ✅ **Comprehensive Testing**: Unit and integration tests with pytest

## System Architecture

### Data Flow

```
Raw Images (171 real + 150 synthetic)
         ↓
    COCO Annotations (723 boxes)
         ↓
  Dataset Preprocessing
  (Resize, Normalize, Split)
         ↓
  ┌──────────┬──────────┬──────────┐
  ↓          ↓          ↓
Train      Val       Test
(70%)      (15%)     (15%)
  ↓          ↓          ↓
  └──────────┬──────────┘
         ↓
  Custom CNN Model
  (5-block architecture)
         ↓
  Bounding Box Predictions
  + Confidence Scores
         ↓
  Web Interface (Streamlit)
  - Dashboard
  - Live Demo
  - Metrics
```

### Component Architecture

```
src/
├── coco_utils.py          # COCO format validation & utilities
├── collect_and_annotate.py # Data collection (reference)
├── dataset.py             # PyTorch Dataset & preprocessing
├── model.py               # Custom CNN architecture
└── train.py               # Training loop & experiment tracking

app.py                      # Streamlit web application
config.yaml                 # Hyperparameters
requirements.txt            # Dependencies
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- CUDA 11.8+ (optional, for GPU acceleration)

### Step 1: Clone Repository

```bash
git clone https://github.com/Shilpatil2801/Auggle-AI-Assessment.git
cd augle_ai_assignment
```

### Step 2: Create Virtual Environment

```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install PyTorch (CPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Or install PyTorch with CUDA support (GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install all project dependencies
pip install -r requirements.txt
```

### Step 4: Set Up Configuration

```bash
# Copy example configuration
cp config.yaml.example config.yaml

# (Optional) Edit config.yaml with your preferences
```

### Step 5: Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import streamlit; print('Streamlit installed successfully')"
```

## Configuration

### Main Configuration File: `config.yaml`

The project uses `config.yaml` for all hyperparameters and settings.

#### Model Configuration

```yaml
model:
  num_anchors: 5
  input_channels: 3
  num_classes: 1
  architecture: "CustomCNN"
```

#### Training Configuration

```yaml
training:
  num_epochs: 50
  learning_rate: 0.001
  batch_size: 32
  early_stopping_patience: 10
  loss_weights:
    lambda_bbox: 1.0
    lambda_iou: 1.0
    lambda_cls: 1.0
```

#### Data Configuration

```yaml
data:
  image_size: 640
  train_split: 0.70
  val_split: 0.15
  test_split: 0.15
```

## Usage

### Web Interface (Recommended)

```bash
# Start Streamlit app
streamlit run app.py

# App will open at http://localhost:8501
```

**Dashboard Pages:**

1. **Dashboard** - Project overview and training metrics
2. **Live Demo** - Upload images for real-time predictions
3. **Metrics** - Detailed training and evaluation analytics

### Model Training

```bash
# Train with default config
python src/train.py

# Custom training parameters
python src/train.py \
  --config config.yaml \
  --seed 42 \
  --device cuda \
  --num_epochs 50 \
  --batch_size 32

# Resume training from checkpoint
python src/train.py --resume models/best_model.pth
```

### Inference

```python
from src.model import RoboticArmDetector, load_checkpoint
import torch
from PIL import Image

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RoboticArmDetector(num_anchors=5, input_channels=3, num_classes=1)
load_checkpoint('models/best_model.pth', model, device=device)
model.eval()

# Prepare image
image = Image.open('image.jpg')
image_tensor = torch.randn(1, 3, 640, 640)  # Replace with preprocessed image

# Predict
with torch.no_grad():
    bbox_preds, class_scores = model(image_tensor.to(device))
    print(f"Predictions shape: {bbox_preds.shape}")
    print(f"Confidence scores shape: {class_scores.shape}")
```

### Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_model.py -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html
```

## Project Structure

```
augle_ai_assignment/
│
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── config.yaml                 # Hyperparameters
├── config.yaml.example         # Config template
├── .gitignore                  # Git ignore rules
├── .env.example                # Environment variables template
│
├── app.py                      # Streamlit web app
│
├── src/                        # Source code
│   ├── __init__.py
│   ├── coco_utils.py          # COCO format utilities
│   ├── dataset.py             # PyTorch Dataset class
│   ├── model.py               # Custom CNN architecture
│   └── train.py               # Training loop
│
├── tests/                      # Test suite
│   ├── __init__.py
│   ├── conftest.py            # Pytest fixtures
│   ├── test_model.py
│   ├── test_dataset.py
│   ├── test_train.py
│   └── fixtures/              # Test data
│       ├── sample_coco.json
│       └── images/
│
├── data/                       # Data directory (not in repo)
│   ├── raw/                   # Raw images
│   ├── annotations/           # COCO JSON
│   └── splits/                # Train/val/test splits
│
├── models/                     # Model checkpoints (not in repo)
│   └── best_model.pth
│
├── logs/                       # Training logs (not in repo)
│   └── training_metrics.json
│
└── outputs/                    # Output artifacts (not in repo)
    ├── accuracy_report.json
    └── evaluation_report.json
```

## API Reference

### COCO Utilities (`src/coco_utils.py`)

```python
from src.coco_utils import validate_coco, convert_bbox_format

# Validate COCO JSON structure
is_valid, errors = validate_coco('data/annotations/instances.json')

# Convert bbox format
bbox_xyxy = convert_bbox_format(
    bbox=[100, 50, 200, 150],
    from_format='xyxy',
    to_format='xywh'
)
```

### Dataset (`src/dataset.py`)

```python
from src.dataset import RoboticArmDataset, get_dataloaders

# Create PyTorch dataloaders
train_loader, val_loader, test_loader = get_dataloaders(
    coco_path='data/annotations/instances.json',
    image_root='data/raw',
    batch_size=32
)

# Access single sample
dataset = RoboticArmDataset(
    coco_path='data/annotations/instances.json',
    image_root='data/raw',
    split='train'
)
image, target = dataset[0]
```

### Model (`src/model.py`)

```python
from src.model import RoboticArmDetector, load_checkpoint
import torch

# Initialize model
model = RoboticArmDetector(
    num_anchors=5,
    input_channels=3,
    num_classes=1
)

# Load checkpoint
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
load_checkpoint('models/best_model.pth', model, device=device)
model.to(device).eval()

# Inference
with torch.no_grad():
    bbox_preds, class_scores = model(images)
```

### Training (`src/train.py`)

```python
from src.train import Trainer, DetectionLoss, set_seed

# Set reproducible seed
set_seed(42)

# Initialize trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    loss_fn=DetectionLoss(),
    device='cuda'
)

# Run training
trainer.train(num_epochs=50, early_stopping_patience=10)
```

## Testing

### Running Tests

```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html

# Specific test file
pytest tests/test_model.py -v
```

### Test Organization

- **Model Tests** (`test_model.py`): Architecture and forward pass
- **Dataset Tests** (`test_dataset.py`): Data loading and preprocessing
- **Training Tests** (`test_train.py`): Training loop and loss functions
- **Integration Tests**: End-to-end pipeline testing

## Performance Metrics

### Model Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | 52.1% |
| **Detection Rate** | 100% |
| **Mean Confidence** | 0.4778 ± 0.1837 |
| **Training Epochs** | 15 |
| **Loss Reduction** | 18.55% |
| **Inference Speed (CPU)** | <500ms/image |
| **Model Size** | 61.3 MB |

### Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Images** | 321 (171 real + 150 synthetic) |
| **Total Annotations** | 723 bounding boxes |
| **Training Set** | 224 images (70%) |
| **Validation Set** | 48 images (15%) |
| **Test Set** | 49 images (15%) |
| **Avg Boxes/Image** | 2.25 |

### Training Progress

**Session 1 (Real Images):**
- Epochs: 5
- Initial Loss: 1.6423
- Final Loss: 1.3251
- Improvement: 19.3%

**Session 2 (Synthetic Images):**
- Epochs: 10
- Initial Loss: 1.6829
- Final Loss: 1.3708
- Improvement: 18.55%

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

```bash
# Reduce batch size in config.yaml
# training:
#   batch_size: 16

# Or use CPU
python src/train.py --device cpu
```

#### 2. Missing Data Files

```bash
# Ensure data directory exists and contains required files
mkdir -p data/raw data/annotations data/splits

# Check COCO JSON file exists
ls -lh data/annotations/instances.json
```

#### 3. Model Not Found

```bash
# Download or train model
python src/train.py

# Verify checkpoint
ls -lh models/best_model.pth
```

#### 4. Streamlit Issues

```bash
# Clear Streamlit cache
streamlit cache clear

# Reinstall Streamlit
pip install --force-reinstall streamlit
```

## Recent Changes

### Version 1.1.0 (Latest)

- ✅ Simplified Streamlit app to 3 core pages
- ✅ Removed redundant script files
- ✅ Enhanced Live Demo with blue bounding boxes
- ✅ Added comprehensive test suite
- ✅ Improved documentation
- ✅ Cleaned up project structure

### Previous Versions

- v1.0.0: Initial release with full pipeline

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Create a feature branch
2. Make your changes
3. Write/update tests
4. Run `pytest` to verify
5. Submit a pull request

## License

This project is licensed under the MIT License - see LICENSE file for details.

## References

- [COCO Dataset Format](https://cocodataset.org/#format-data)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Weights & Biases](https://wandb.ai/)

## Support

For issues, questions, or suggestions:

1. Check [Troubleshooting](#troubleshooting) section
2. Create a GitHub Issue with detailed information
3. Review existing issues for solutions

---

**Last Updated**: January 2025
**Version**: 1.1.0
**Repository**: https://github.com/Shilpatil2801/Auggle-AI-Assessment
