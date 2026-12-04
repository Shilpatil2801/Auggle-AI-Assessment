# Industrial Robotic Arm Object Detection with LLM-Based Dataset Auditing

A complete machine learning pipeline for detecting industrial robotic arms in images using deep learning, computer vision, and intelligent dataset auditing powered by large language models (LLMs).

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
- [Troubleshooting](#troubleshooting)
- [Performance Metrics](#performance-metrics)
- [Contributing](#contributing)

## Overview

This project implements an end-to-end machine learning pipeline for detecting industrial robotic arms in images. The system automates:

1. **Data Collection**: Web scraping of industrial robotic arm images
2. **Annotation**: Automatic bounding box generation using Grounding DINO
3. **Model Training**: Custom CNN architecture with PyTorch
4. **Intelligent Auditing**: LLM-powered dataset quality analysis with RAG (Retrieval-Augmented Generation)

## Features

- ✅ **Automated Data Collection**: Playwright-based web scraper for 150+ images
- ✅ **Foundation Model Integration**: Grounding DINO for zero-shot object detection
- ✅ **COCO Format Support**: Industry-standard annotation format with validation
- ✅ **PyTorch Integration**: Custom Dataset class with multi-worker data loading
- ✅ **Custom CNN Architecture**: 5-block convolutional neural network for detection
- ✅ **Advanced Training**: Combined loss (MSE + IoU), learning rate scheduling, early stopping
- ✅ **Experiment Tracking**: Weights & Biases integration for reproducible experiments
- ✅ **LLM Integration**: Support for OpenAI, Anthropic, and Ollama
- ✅ **RAG-Based Auditing**: Vector database (FAISS) with semantic search capabilities
- ✅ **Tool-Based Analysis**: Automated dataset quality and model performance reporting
- ✅ **Reproducibility**: Fixed random seeds, logged configurations, deterministic training

## System Architecture

### Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    Data Collection Layer                         │
│  Playwright Scraper → Image Downloads → Grounding DINO          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ↓
                    ┌──────────────────────┐
                    │  COCO Annotations    │
                    │  (instances.json)    │
                    └──────────┬───────────┘
                               │
                 ┌─────────────┼─────────────┐
                 ↓             ↓             ↓
           ┌─────────────┐ ┌───────┐ ┌──────────┐
           │  COCO Utils │ │Dataset│ │Splits    │
           │ (Validation)│ │Prep   │ │Creation  │
           └──────┬──────┘ └───┬───┘ └────┬─────┘
                  │            │          │
                  └────────────┬┴──────────┘
                               │
                     ┌─────────▼──────────┐
                     │   PyTorch Dataset   │
                     │   & DataLoader      │
                     └────────┬─────────────┘
                              │
           ┌──────────────────┼──────────────────┐
           ↓                  ↓                  ↓
      ┌────────┐          ┌───────┐        ┌──────────┐
      │ Train  │          │ Val   │        │ Test     │
      │ Set    │          │ Set   │        │ Set      │
      └────┬───┘          └───┬───┘        └────┬─────┘
           │                  │                 │
           └──────────────────┼─────────────────┘
                              │
                     ┌────────▼──────────┐
                     │  Custom CNN Model  │
                     │  (Detection Head)  │
                     └────────┬──────────┘
                              │
           ┌──────────────────┼──────────────────┐
           ↓                  ↓                  ↓
      ┌──────────┐    ┌───────────┐    ┌──────────────┐
      │Training  │    │ Validation│    │  Weights &   │
      │Loop      │    │  Loop     │    │  Biases      │
      └────┬─────┘    └─────┬─────┘    └──────┬───────┘
           │                │                 │
           └────────────────┼─────────────────┘
                            │
              ┌─────────────▼────────────┐
              │  Checkpoint Management   │
              │  (Best Model Saving)     │
              └───────────┬──────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ↓                 ↓                 ↓
   ┌────────┐      ┌──────────┐      ┌───────────┐
   │Training│      │Embedding │      │   FAISS   │
   │Metrics │      │Generator │      │Vector DB  │
   └────┬───┘      └────┬─────┘      └─────┬─────┘
        │               │                   │
        └───────────────┼───────────────────┘
                        │
              ┌─────────▼────────────┐
              │  LLM Query Engine    │
              │  (OpenAI/Anthropic)  │
              └───────────┬──────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ↓                 ↓                 ↓
   ┌────────┐      ┌──────────┐      ┌──────────┐
   │Dataset │      │ Model    │      │Quality   │
   │Quality │      │Performance│    │Report    │
   │Report  │      │Report     │    │          │
   └────────┘      └──────────┘      └──────────┘
```

### Component Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Project Components                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  src/                                                             │
│  ├── coco_utils.py         # COCO format validation & utilities   │
│  ├── collect_and_annotate.py  # Data collection pipeline         │
│  ├── dataset.py            # PyTorch Dataset & preprocessing     │
│  ├── model.py              # Custom CNN architecture             │
│  ├── train.py              # Training loop & experiment tracking  │
│  └── llm_auditor.py        # LLM-based data auditing             │
│                                                                   │
│  data/                                                            │
│  ├── raw/                  # Downloaded images                   │
│  ├── processed/            # Processed images (optional)         │
│  ├── annotations/          # COCO JSON files                     │
│  └── splits/               # Train/val/test split files          │
│                                                                   │
│  models/                   # Saved model checkpoints             │
│  logs/                     # Training metrics & logs             │
│  tests/                    # Unit and integration tests          │
│  outputs/                  # Predictions & visualizations        │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- CUDA 11.8+ (optional, for GPU acceleration)

### Step 1: Clone Repository

```bash
git clone https://github.com/your-org/robotic-arm-detection.git
cd robotic-arm-detection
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

# Install Playwright browsers (required for web scraping)
playwright install
```

### Step 4: Set Up Environment Variables

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your API keys
# Required keys:
#   - OPENAI_API_KEY (for LLM auditor)
#   - WANDB_API_KEY (for experiment tracking)
```

### Step 5: Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import transformers; print('Transformers installed successfully')"
```

## Configuration

### Main Configuration File: `config.yaml`

The project uses `config.yaml` for all hyperparameters and settings. Key sections:

#### Data Collection Settings

```yaml
data_collection:
  min_images: 150
  confidence_threshold: 0.35
  device: "cuda"  # or "cpu"
```

#### Model Configuration

```yaml
model:
  num_anchors: 5
  input_channels: 3
  num_classes: 1  # Industrial robotic arm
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

### Environment Variables: `.env`

Required variables for external services:

```
OPENAI_API_KEY=sk-...          # For LLM auditor
ANTHROPIC_API_KEY=...           # Alternative LLM
WANDB_API_KEY=...               # For experiment tracking
DEVICE=cuda                      # GPU or CPU
```

## Usage

### Complete End-to-End Pipeline

```bash
# 1. Collect and annotate images
python src/collect_and_annotate.py

# 2. Verify data collection
python -c "
from src.coco_utils import validate_coco
valid, errors = validate_coco('data/annotations/instances.json')
print(f'COCO validation: {valid}')
"

# 3. Create dataset splits
python src/dataset.py --create-splits

# 4. Train model
python src/train.py --config config.yaml --seed 42 --device cuda

# 5. Audit dataset quality
python src/llm_auditor.py --query "How is my dataset quality?"
```

### Individual Commands

#### Data Collection

```bash
# Collect images using Playwright and annotate with Grounding DINO
python src/collect_and_annotate.py

# Options:
# --min_images 200          # Collect at least 200 images
# --output_dir data/raw     # Save to custom directory
# --dry_run                 # Preview without downloading
```

#### Model Training

```bash
# Train with default config
python src/train.py

# Custom training parameters
python src/train.py \
  --config config.yaml \
  --seed 42 \
  --device cuda \
  --num_epochs 100 \
  --learning_rate 0.0001 \
  --batch_size 16

# Resume training from checkpoint
python src/train.py --resume models/best_model.pth
```

#### Dataset Auditing

```bash
# Query the LLM auditor
python src/llm_auditor.py --query "What are the top issues in my dataset?"

# Examples of queries:
# "How is my dataset quality?"
# "What patterns do you see in the bounding boxes?"
# "Are there any under-represented areas?"
# "Analyze my model performance"
```

#### Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_dataset.py -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html

# Run only unit tests (excluding integration tests)
pytest tests/unit/ -v

# Run only integration tests
pytest tests/integration/ -v
```

## Project Structure

```
robotic-arm-detection/
│
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── config.yaml                 # Hyperparameters and settings
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules
│
├── src/                        # Source code
│   ├── __init__.py
│   ├── coco_utils.py          # COCO format utilities
│   ├── collect_and_annotate.py # Data collection pipeline
│   ├── dataset.py             # PyTorch Dataset class
│   ├── model.py               # Custom CNN architecture
│   ├── train.py               # Training loop
│   └── llm_auditor.py         # LLM auditing module
│
├── tests/                      # Test suite
│   ├── __init__.py
│   ├── conftest.py            # Pytest fixtures
│   ├── unit/
│   │   ├── test_coco_utils.py
│   │   ├── test_dataset.py
│   │   ├── test_model.py
│   │   └── test_train.py
│   ├── integration/
│   │   └── test_pipeline.py
│   └── fixtures/              # Test data
│       └── sample_coco.json
│
├── data/                       # Data directory
│   ├── raw/                   # Raw downloaded images
│   ├── processed/             # Processed images
│   ├── annotations/           # COCO JSON annotations
│   └── splits/                # Train/val/test splits
│
├── models/                     # Saved model checkpoints
│   └── best_model.pth
│
├── logs/                       # Training logs and metrics
│   └── training_metrics.json
│
└── outputs/                    # Output artifacts
    ├── plots/                 # Visualizations
    └── predictions/           # Model predictions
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

# Initialize model
model = RoboticArmDetector(
    num_anchors=5,
    input_channels=3,
    num_classes=1
)

# Load checkpoint
load_checkpoint('models/best_model.pth', model)

# Inference
outputs = model(images)  # Returns (bbox_preds, class_scores)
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

### LLM Auditor (`src/llm_auditor.py`)

```python
from src.llm_auditor import DatasetAuditor

# Initialize auditor
auditor = DatasetAuditor(
    coco_path='data/annotations/instances.json',
    llm_provider='openai',
    embedding_model='sentence-transformers/all-MiniLM-L6-v2'
)

# Query auditor
response = auditor.query("How is my dataset quality?")
print(response)
```

## Testing

The project includes comprehensive unit and integration tests.

### Running Tests

```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html

# Specific test file
pytest tests/unit/test_model.py -v

# Specific test function
pytest tests/unit/test_model.py::test_model_forward_pass -v
```

### Test Organization

- **Unit Tests** (`tests/unit/`): Test individual components
  - `test_coco_utils.py`: COCO validation and utilities
  - `test_dataset.py`: Dataset loading and preprocessing
  - `test_model.py`: Model architecture and forward pass
  - `test_train.py`: Training loop and loss functions

- **Integration Tests** (`tests/integration/`): Test component interactions
  - `test_pipeline.py`: Full end-to-end pipeline

## Troubleshooting

### Common Issues and Solutions

#### 1. CUDA Out of Memory (OOM)

```bash
# Reduce batch size
python src/train.py --batch_size 16

# Or use CPU
python src/train.py --device cpu

# Monitor GPU memory
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,nounits,noheader -l 1
```

#### 2. Playwright Installation Issues

```bash
# Reinstall Playwright
pip install --force-reinstall playwright

# Install browsers
playwright install

# Install system dependencies (Linux only)
playwright install-deps
```

#### 3. Missing Grounding DINO Model

```bash
# The model will auto-download on first use
# If download fails, manually download:
# https://huggingface.co/IDEA-Research/grounding-dino-base

# Or use CPU-based fallback
python src/collect_and_annotate.py --device cpu
```

#### 4. API Key Issues

```bash
# Verify .env file exists and contains keys
cat .env

# Test OpenAI API
python -c "import openai; openai.api_key = 'sk-...'; print('API key valid')"

# Test WANDB
wandb login  # Will prompt for API key
```

#### 5. Data Not Found

```bash
# Ensure directory structure exists
mkdir -p data/raw data/annotations data/processed data/splits
mkdir -p models logs outputs/plots outputs/predictions

# Verify COCO JSON
ls -lh data/annotations/instances.json
```

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG

# Or set in .env
LOG_LEVEL=DEBUG

# Run with verbose output
python src/train.py -v --debug
```

## Performance Metrics

### Expected Performance

| Metric | Target | Achieved |
|--------|--------|----------|
| **Data Collection** | | |
| Images collected | ≥150 | - |
| Annotation time | <5 min | - |
| **Model Training** | | |
| Training time/epoch | <10 min | - |
| Final accuracy | >60% | - |
| Validation loss | <0.1 | - |
| **Inference** | | |
| Speed (CPU) | <500ms/image | - |
| Speed (GPU) | <100ms/image | - |
| Memory (GPU) | <4GB | - |
| **Data Loading** | | |
| Batch load time | <2s (batch=32) | - |
| Multi-worker support | ✓ | - |

### Profiling

```bash
# Profile training
python -m cProfile -s cumulative src/train.py

# Profile data loading
python -c "
from src.dataset import get_dataloaders
import time

train_loader, _, _ = get_dataloaders(batch_size=32)
start = time.time()
for batch in train_loader:
    pass
print(f'Total time: {time.time() - start:.2f}s')
"
```

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Create a feature branch
2. Make your changes
3. Write/update tests
4. Run `pytest` to verify
5. Submit a pull request

## License

This project is licensed under the MIT License - see LICENSE file for details.


```

## References

- [COCO Dataset Format](https://cocodataset.org/#format-data)
- [Grounding DINO](https://arxiv.org/abs/2303.05499)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Weights & Biases](https://wandb.ai/)
- [FAISS Vector Database](https://github.com/facebookresearch/faiss)

## Support

For issues, questions, or suggestions:

1. Check [Troubleshooting](#troubleshooting) section
2. Review existing [GitHub Issues](https://github.com/your-org/robotic-arm-detection/issues)
3. Create a new issue with detailed information
4. Contact: support@example.com

---

**Last Updated**: December 2024  
**Version**: 1.0.0  
**Maintainer**: Your Organization
