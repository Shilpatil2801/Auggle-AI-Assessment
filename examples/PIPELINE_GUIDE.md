# Industrial Robotic Arm Detection Pipeline - User Guide

## Overview

The `run_pipeline.py` script provides a complete, production-ready implementation of the full machine learning pipeline for industrial robotic arm detection. It orchestrates three major stages:

1. **Data Collection & Annotation** - Automated web scraping and AI-powered annotation
2. **Model Training** - Deep learning with experiment tracking
3. **Dataset Auditing** - LLM-powered quality analysis

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    PIPELINE ORCHESTRATOR                         │
│                   (examples/run_pipeline.py)                     │
└──────────────────┬────────────────────────────────┬──────────────┘
                   │                                │
         ┌─────────▼─────────┐          ┌─────────▼──────────┐
         │  Stage 1: Collect │          │  Configuration     │
         │  - Scrape images  │          │  - config.yaml     │
         │  - Annotate       │          │  - CLI args        │
         │  - COCO format    │          │  - Logging         │
         └───────────────────┘          └────────────────────┘
                   │
         ┌─────────▼─────────┐
         │  Stage 2: Train   │
         │  - Model init     │
         │  - Training loop  │
         │  - Checkpointing  │
         │  - W&B tracking   │
         └───────────────────┘
                   │
         ┌─────────▼──────────┐
         │  Stage 3: Audit    │
         │  - Embedding       │
         │  - Vector DB       │
         │  - LLM queries     │
         │  - Reports         │
         └────────────────────┘
```

## Key Features

### 1. Flexible Stage Execution
- Run all stages or skip any combination
- Useful for iteration and experimentation
- Resume from checkpoints

### 2. Configuration Management
- YAML-based configuration system
- Command-line parameter overrides
- Reproducible runs with seed control

### 3. Comprehensive Logging
- Structured logging with timestamps
- Progress indicators (✓, ✗)
- Debug mode for troubleshooting
- Summary reports

### 4. Error Handling
- Graceful failures with informative messages
- Automatic recovery from missing data
- Clear error reporting

## Running the Pipeline

### Basic Usage

```bash
# Complete pipeline
python examples/run_pipeline.py --config config.yaml

# Just collection
python examples/run_pipeline.py --config config.yaml \
  --skip-training --skip-audit

# Just training
python examples/run_pipeline.py --config config.yaml \
  --skip-collection --skip-audit

# Just auditing
python examples/run_pipeline.py --config config.yaml \
  --skip-collection --skip-training
```

### Advanced Usage

```bash
# Custom hyperparameters
python examples/run_pipeline.py --config config.yaml \
  --seed 123 \
  --device cuda \
  --batch-size 64 \
  --lr 0.0001

# Debug mode
python examples/run_pipeline.py --config config.yaml \
  --log-level DEBUG

# CPU-only training
python examples/run_pipeline.py --config config.yaml \
  --device cpu \
  --batch-size 16
```

## Stage Details

### Stage 1: Data Collection & Annotation

**Purpose**: Gather and automatically annotate training data

**What It Does**:
- Uses Playwright to scrape images from web
- Applies Grounding DINO for automatic bounding box detection
- Generates COCO-format annotations
- Validates annotation quality

**Configuration** (`config.yaml`):
```yaml
data_collection:
  min_images: 150                    # Minimum images to collect
  search_queries:                    # Search terms
    - "industrial robotic arm"
    - "manufacturing robot arm"
  output_dir: "data/raw"             # Where to save images
  headless_browser: true             # Run browser in headless mode
  timeout_seconds: 30                # Timeout per image download

annotation:
  model_name: "IDEA-Research/grounding-dino-base"
  confidence_threshold: 0.35         # Bounding box confidence
  device: "cuda"                     # GPU or CPU
  text_prompt: "industrial robotic arm"
```

**Outputs**:
- `data/raw/image_*.jpg` - Collected images
- `data/annotations/instances.json` - COCO format annotations

**Typical Duration**: 10-20 minutes (depending on internet speed)

**Troubleshooting**:
- Slow collection? Check internet connection and timeout settings
- Low quality annotations? Adjust `confidence_threshold`
- Not enough images? Add more search queries

### Stage 2: Model Training

**Purpose**: Train custom CNN model on collected data

**What It Does**:
- Loads and validates dataset from COCO annotations
- Initializes 5-block CNN architecture
- Trains with custom loss combining MSE + IoU
- Applies learning rate scheduling
- Implements early stopping
- Logs metrics to Weights & Biases
- Saves best model checkpoint

**Configuration** (`config.yaml`):
```yaml
training:
  num_epochs: 50
  learning_rate: 0.001
  optimizer: "Adam"
  scheduler: "ReduceLROnPlateau"
  early_stopping_patience: 10
  batch_size: 32
  checkpoint_dir: "models"
  best_model_path: "models/best_model.pth"

dataloader:
  batch_size: 32
  num_workers: 4
  pin_memory: true
  shuffle_train: true

dataset:
  splits:
    train: 0.70
    val: 0.15
    test: 0.15
```

**Outputs**:
- `models/best_model.pth` - Best model checkpoint
- `logs/training_metrics.json` - Training curves
- W&B project - Interactive visualizations

**Typical Duration**: 15-30 minutes (GPU accelerated)

**Monitoring Training**:
1. Check console output for epoch progress
2. Visit W&B project for real-time metrics
3. Review `logs/training_metrics.json` after completion

**Troubleshooting**:
- Out of memory? Reduce `batch_size`
- Slow training? Use GPU with `--device cuda`
- Loss not decreasing? Adjust `learning_rate`

### Stage 3: Dataset Auditing

**Purpose**: Analyze dataset quality using LLM-powered insights

**What It Does**:
- Embeds annotations using sentence transformers
- Builds FAISS vector database
- Queries LLM with RAG interface
- Generates quality and performance reports
- Demonstrates tool-calling capabilities

**Configuration** (`config.yaml`):
```yaml
llm_auditor:
  llm_provider: "openai"             # or "anthropic", "ollama"
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  vector_db_type: "faiss"            # or "chroma"
  temperature: 0.7                   # LLM creativity
  max_tokens: 500                    # Response length
```

**Example Queries**:
- "What is the overall quality of my dataset?"
- "Are there any performance issues with my model?"
- "What are the main characteristics of the annotations?"
- "Should I address any specific issues in the dataset?"

**Requirements**:
- LLM API key (OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.)
- Internet connection for LLM calls
- Valid COCO annotations file

**Typical Duration**: 2-5 minutes

**Setup**:
```bash
# Set LLM provider key
export OPENAI_API_KEY="sk-..."

# Or for Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Or use local Ollama
# Start Ollama first: ollama serve
```

**Troubleshooting**:
- API key error? Set environment variable before running
- No response? Check internet connection and API quota
- Want to skip? Use `--skip-audit` flag

## Configuration Files

### config.yaml
Main configuration file with all hyperparameters:
```bash
# View current config
cat config.yaml

# Edit config
# - Change learning_rate, batch_size, num_epochs, etc.
# - Adjust data collection parameters
# - Modify LLM auditor settings
```

### Environment Variables
```bash
# LLM Integration
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# Weights & Biases
export WANDB_API_KEY="..."

# Logging
export LOG_LEVEL="DEBUG"  # or INFO, WARNING, ERROR
```

## Output Structure

```
project_root/
├── config.yaml                      # Configuration
├── examples/
│   ├── run_pipeline.py              # This script
│   ├── README.md                    # Quick start
│   └── PIPELINE_GUIDE.md            # This guide
│
├── data/
│   ├── raw/                         # Collected images
│   │   ├── image_1.jpg
│   │   ├── image_2.jpg
│   │   └── ...
│   ├── annotations/
│   │   └── instances.json           # COCO annotations
│   ├── processed/                   # Processed data
│   └── splits/
│       ├── train_indices.json
│       ├── val_indices.json
│       └── test_indices.json
│
├── models/
│   ├── best_model.pth               # Trained model
│   └── checkpoint_epoch_10.pth      # Intermediate checkpoints
│
├── logs/
│   └── training_metrics.json        # Training curves
│
└── outputs/
    ├── plots/                       # Visualizations
    └── predictions/                 # Inference results
```

## Performance Expectations

### Typical Execution Times
- **Data Collection**: 10-20 min (network dependent)
- **Model Training**: 15-30 min (GPU dependent)
- **Dataset Auditing**: 2-5 min (LLM dependent)
- **Total**: ~30-60 min

### Expected Metrics
- **Model Validation Accuracy**: > 60%
- **Dataset Quality**: 80%+ usable annotations
- **Training Loss**: Monotonically decreasing

## Common Workflows

### Workflow 1: Quick Prototype
```bash
# 1. Collect small sample
python examples/run_pipeline.py --config config.yaml \
  --skip-training --skip-audit

# 2. Edit config.yaml: set min_images = 50, reduce epochs

# 3. Run everything
python examples/run_pipeline.py --config config.yaml
```

### Workflow 2: Hyperparameter Tuning
```bash
# 1. Run with defaults
python examples/run_pipeline.py --config config.yaml \
  --skip-collection

# 2. Try different learning rates
python examples/run_pipeline.py --config config.yaml \
  --skip-collection --lr 0.0001

# 3. Try different batch sizes
python examples/run_pipeline.py --config config.yaml \
  --skip-collection --batch-size 64
```

### Workflow 3: Data Analysis
```bash
# 1. Collect and annotate
python examples/run_pipeline.py --config config.yaml \
  --skip-training --skip-audit

# 2. Audit only
python examples/run_pipeline.py --config config.yaml \
  --skip-collection --skip-training

# 3. Review audit responses for improvement areas
```

### Workflow 4: Production Run
```bash
# 1. Full pipeline with best settings
python examples/run_pipeline.py --config config.yaml \
  --seed 42 --device cuda --batch-size 32 --lr 0.001

# 2. Wait for completion
# 3. Load model from models/best_model.pth
# 4. Deploy to production
```

## Troubleshooting Guide

### "Config file not found"
```bash
# Solution 1: Use full path
python examples/run_pipeline.py --config /path/to/config.yaml

# Solution 2: Check current directory
ls -la config.yaml
pwd

# Solution 3: Create default config
cp config.yaml.example config.yaml
```

### "No module named 'collect_and_annotate'"
```bash
# Make sure you're in project root
cd /path/to/auggleai/augle_ai_assignment

# Check Python path
python -c "import sys; print(sys.path)"

# Try again
python examples/run_pipeline.py --config config.yaml
```

### "CUDA out of memory"
```bash
# Option 1: Reduce batch size
python examples/run_pipeline.py --config config.yaml \
  --device cuda --batch-size 8

# Option 2: Use CPU
python examples/run_pipeline.py --config config.yaml \
  --device cpu

# Option 3: Edit config.yaml and reduce batch_size globally
```

### "LLM API key error"
```bash
# Check if key is set
echo $OPENAI_API_KEY  # Linux/Mac
echo %OPENAI_API_KEY%  # Windows

# Set key
export OPENAI_API_KEY="sk-..."

# Try again
python examples/run_pipeline.py --config config.yaml
```

### "Dataset annotation not found"
```bash
# Option 1: Run collection first
python examples/run_pipeline.py --config config.yaml \
  --skip-training --skip-audit

# Option 2: Check COCO path in config.yaml
# Make sure dataset.coco_annotations_path exists

# Option 3: Use skip to avoid this stage
python examples/run_pipeline.py --config config.yaml \
  --skip-audit
```

### "Model training doesn't converge"
```bash
# Try reducing learning rate
python examples/run_pipeline.py --config config.yaml \
  --skip-collection --lr 0.0001

# Or try different batch size
python examples/run_pipeline.py --config config.yaml \
  --skip-collection --batch-size 16

# Edit config.yaml for more detailed tuning
```

## Advanced Customization

### Add Custom Search Queries
Edit `config.yaml`:
```yaml
data_collection:
  search_queries:
    - "industrial robotic arm picking"
    - "collaborative robot arm"
    - "FANUC robot arm"
```

### Change Model Architecture
Edit `src/model.py` and update `config.yaml`:
```yaml
model:
  architecture: "CustomCNN"  # Or implement new architecture
  num_anchors: 5
  num_classes: 1
```

### Use Different LLM Provider
Edit `config.yaml`:
```yaml
llm_auditor:
  llm_provider: "anthropic"  # or "ollama"
  temperature: 0.5
  max_tokens: 1000
```

### Enable Distributed Training
Edit `config.yaml`:
```yaml
training:
  use_distributed: true
  num_gpus: 2
```

## Integration with Other Tools

### Weights & Biases
```bash
# Set up W&B
wandb login

# View training dashboard
# Visit https://wandb.ai/your-username/robotic-arm-detection
```

### Jupyter Notebooks
```python
# In Jupyter
import sys
sys.path.insert(0, 'src')

from train import Trainer, TrainingConfig

config = TrainingConfig.from_yaml('config.yaml')
trainer = Trainer(config)
model_path, metrics = trainer.train()
```

### Production Deployment
```python
import torch
from src.model import DetectionModel

# Load trained model
model = DetectionModel()
state = torch.load('models/best_model.pth')
model.load_state_dict(state)

# Use for inference
predictions = model(image_batch)
```

## Performance Optimization

### GPU Acceleration
```bash
# Verify CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Run on GPU
python examples/run_pipeline.py --config config.yaml --device cuda
```

### Batch Processing
```bash
# Increase batch size for faster training
python examples/run_pipeline.py --config config.yaml --batch-size 64

# But reduce if out of memory
python examples/run_pipeline.py --config config.yaml --batch-size 8
```

### Data Loading
```yaml
# In config.yaml
dataloader:
  num_workers: 4  # Increase for faster loading
  pin_memory: true  # For GPU training
```

## Monitoring and Logging

### Real-time Monitoring
```bash
# Watch logs as they're written
tail -f logs/training_metrics.json

# Or use W&B dashboard
# https://wandb.ai/your-username/robotic-arm-detection
```

### Debug Mode
```bash
# Enable detailed logging
python examples/run_pipeline.py --config config.yaml \
  --log-level DEBUG
```

### Metrics Review
```python
import json

# Load training metrics
with open('logs/training_metrics.json') as f:
    metrics = json.load(f)

print(f"Best validation accuracy: {metrics['best_val_accuracy']}")
print(f"Final training loss: {metrics['final_train_loss']}")
```

## Next Steps After Pipeline Execution

### 1. Analyze Results
- Check `logs/training_metrics.json`
- Review W&B project
- Read LLM audit responses

### 2. Improve Dataset
- Address issues found in audit
- Collect more data if needed
- Re-annotate problematic samples

### 3. Fine-tune Model
- Adjust hyperparameters
- Run with different seeds
- Experiment with architectures

### 4. Deploy Model
- Load from `models/best_model.pth`
- Create inference API
- Deploy to production

### 5. Monitor Performance
- Track metrics in production
- Collect new data periodically
- Retrain as needed

## Support and Troubleshooting

For more information:
- See `examples/README.md` for quick start
- Check individual module docstrings
- Review `config.yaml` for all settings
- Run with `--help` for command-line options

```bash
# Get help
python examples/run_pipeline.py --help

# Check script docstring
python -c "import examples.run_pipeline as p; print(p.__doc__)"
```

## Contributing

To extend the pipeline:

1. Add new stages in `run_pipeline.py`
2. Create configuration sections in `config.yaml`
3. Add command-line arguments
4. Update this guide

## Version Information

- **Python**: 3.8+
- **PyTorch**: 1.9+
- **Main Dependencies**: 
  - playwright
  - grounding-dino
  - torch
  - yaml
  - faiss
  - sentence-transformers

See `requirements.txt` for full list.
