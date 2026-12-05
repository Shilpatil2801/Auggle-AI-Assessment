# Example Usage Scripts

This directory contains example scripts demonstrating how to use the Industrial Robotic Arm Detection pipeline.

## run_pipeline.py

**Complete end-to-end pipeline orchestrator** that demonstrates all major components of the system.

### Overview

The `run_pipeline.py` script automates the complete ML pipeline with three main stages:

1. **Data Collection** - Web scraping and automatic annotation
2. **Model Training** - CNN training with experiment tracking
3. **Dataset Auditing** - LLM-powered quality analysis

### Quick Start

```bash
# Run the complete pipeline
python examples/run_pipeline.py --config config.yaml

# Run with custom settings
python examples/run_pipeline.py --config config.yaml --seed 123 --device cuda --batch-size 32
```

### Common Usage Patterns

#### 1. Full Pipeline Execution
```bash
# Default configuration, all stages
python examples/run_pipeline.py --config config.yaml
```

This will:
- Scrape 150+ images and generate annotations
- Train the CNN model
- Audit the dataset with LLM queries

#### 2. Skip Data Collection (Use Existing Data)
```bash
# Already have annotated data, skip scraping
python examples/run_pipeline.py --config config.yaml --skip-collection
```

Use this when you've already collected data and want to retrain the model.

#### 3. Skip Model Training
```bash
# Only collect data and audit
python examples/run_pipeline.py --config config.yaml --skip-training
```

Use this to quickly iterate on data collection without waiting for training.

#### 4. Only Run Auditing
```bash
# Analyze existing dataset without collecting or training
python examples/run_pipeline.py \
  --config config.yaml \
  --skip-collection \
  --skip-training
```

Use this to perform LLM-based quality analysis on existing data.

#### 5. Custom Hyperparameters
```bash
# Override config.yaml settings from command line
python examples/run_pipeline.py \
  --config config.yaml \
  --seed 42 \
  --device cuda \
  --batch-size 32 \
  --lr 0.001
```

The script will use command-line values instead of config.yaml for these parameters.

#### 6. Debug Mode
```bash
# Enable detailed logging
python examples/run_pipeline.py --config config.yaml --log-level DEBUG
```

### Command-Line Arguments

```
positional arguments:
  None

optional arguments:
  -h, --help                 Show help message and exit
  --config CONFIG            Path to configuration YAML file
                             (default: config.yaml)
  
  --skip-collection          Skip data collection stage
  --skip-training            Skip model training stage
  --skip-audit               Skip dataset auditing stage
  
  --seed SEED                Random seed for reproducibility
                             (default: 42)
  
  --device {cuda,cpu}        Compute device
                             (default: from config.yaml)
  
  --batch-size BATCH_SIZE    Batch size for DataLoader
                             (default: from config.yaml)
  
  --lr LR                    Learning rate
                             (default: from config.yaml)
  
  --log-level {DEBUG,INFO,WARNING,ERROR}
                             Logging verbosity
                             (default: INFO)
```

### Stage Details

#### Stage 1: Data Collection & Annotation

**What it does:**
- Uses Playwright to scrape images from web
- Automatically annotates images using Grounding DINO
- Generates COCO format annotations
- Stores results in `data/raw/` and `data/annotations/`

**Configuration:**
```yaml
data_collection:
  min_images: 150
  search_queries:
    - "industrial robotic arm"
    - "manufacturing robot arm"
  output_dir: "data/raw"
  headless_browser: true
  timeout_seconds: 30

annotation:
  model_name: "IDEA-Research/grounding-dino-base"
  confidence_threshold: 0.35
  device: "cuda"
```

**Output:**
- Images: `data/raw/image_*.jpg`
- Annotations: `data/annotations/instances.json`

#### Stage 2: Model Training

**What it does:**
- Loads and validates COCO dataset
- Initializes 5-block CNN architecture
- Trains with combined loss (MSE + IoU)
- Applies learning rate scheduling and early stopping
- Tracks metrics with Weights & Biases
- Saves best model checkpoint

**Configuration:**
```yaml
training:
  num_epochs: 50
  learning_rate: 0.001
  optimizer: "Adam"
  batch_size: 32
  early_stopping_patience: 10
  checkpoint_dir: "models"
  best_model_path: "models/best_model.pth"
```

**Output:**
- Best model: `models/best_model.pth`
- Training metrics: `logs/training_metrics.json`
- W&B logs: https://wandb.ai/

#### Stage 3: Dataset Auditing

**What it does:**
- Embeds annotations using sentence transformers
- Builds FAISS vector database for semantic search
- Queries LLM with RAG for dataset insights
- Generates quality and performance reports
- Demonstrates tool-calling capabilities

**Example Audit Queries:**
1. "What is the overall quality of my dataset?"
2. "Are there any performance issues with my model?"
3. "What are the main characteristics of the annotations?"
4. "Should I address any specific issues in the dataset?"

**Configuration:**
```yaml
llm_auditor:
  llm_provider: "openai"
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  vector_db_type: "faiss"
  temperature: 0.7
  max_tokens: 500
```

**Requirements:**
- LLM API key (OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.)
- Internet connection
- Sufficient COCO annotations file

### Environment Setup

#### Prerequisites
```bash
# Install dependencies
pip install -r requirements.txt

# Set LLM API key (for auditing stage)
export OPENAI_API_KEY="your-api-key-here"  # Linux/Mac
# or
set OPENAI_API_KEY=your-api-key-here      # Windows
```

#### Configuration Files
- Main config: `config.yaml` (customize hyperparameters)
- Logging: `config.yaml` → `logging` section
- Paths: `config.yaml` → `paths` section

### Output Structure

After running the pipeline, you'll find:

```
project_root/
├── data/
│   ├── raw/                          # Collected images
│   │   ├── image_1.jpg
│   │   ├── image_2.jpg
│   │   └── ...
│   ├── annotations/
│   │   └── instances.json           # COCO format annotations
│   └── splits/
│       ├── train_indices.json       # Train/val/test split indices
│       ├── val_indices.json
│       └── test_indices.json
├── models/
│   └── best_model.pth               # Trained model checkpoint
├── logs/
│   └── training_metrics.json        # Training curves and metrics
└── outputs/
    ├── plots/                       # Visualizations
    └── predictions/                 # Inference results
```

### Troubleshooting

#### Issue: "Config file not found"
```bash
# Make sure config.yaml exists in the project root
ls config.yaml

# Or specify full path
python examples/run_pipeline.py --config /path/to/config.yaml
```

#### Issue: "No module named 'collect_and_annotate'"
```bash
# Make sure you're running from project root
cd /path/to/auggleai/augle_ai_assignment
python examples/run_pipeline.py --config config.yaml
```

#### Issue: "LLM auditing failed - API key error"
```bash
# Set LLM provider's API key
export OPENAI_API_KEY="sk-..."

# Or use --skip-audit to skip this stage
python examples/run_pipeline.py --config config.yaml --skip-audit
```

#### Issue: "CUDA out of memory"
```bash
# Use CPU or reduce batch size
python examples/run_pipeline.py \
  --config config.yaml \
  --device cpu \
  --batch-size 8
```

#### Issue: "Dataset annotation not found"
```bash
# Run collection stage first
python examples/run_pipeline.py \
  --config config.yaml \
  --skip-training \
  --skip-audit

# Then audit or train
python examples/run_pipeline.py \
  --config config.yaml \
  --skip-collection
```

### Customization

#### Modify Search Queries
Edit `config.yaml`:
```yaml
data_collection:
  search_queries:
    - "your custom query 1"
    - "your custom query 2"
    - "your custom query 3"
```

#### Change Model Hyperparameters
```bash
python examples/run_pipeline.py \
  --config config.yaml \
  --batch-size 64 \
  --lr 0.0005
```

#### Use Different LLM Provider
Edit `config.yaml`:
```yaml
llm_auditor:
  llm_provider: "anthropic"  # or "ollama"
  temperature: 0.5
  max_tokens: 1000
```

#### Enable GPU Training
```bash
python examples/run_pipeline.py \
  --config config.yaml \
  --device cuda
```

### Expected Performance

Typical pipeline execution times (on 150 images, batch_size=32):
- **Data Collection**: 10-20 minutes (network-dependent)
- **Model Training**: 15-30 minutes (device-dependent)
- **Dataset Auditing**: 2-5 minutes (LLM-dependent)

**Total**: ~30-60 minutes for complete pipeline

### Next Steps

After running the pipeline:

1. **Review Results**
   - Check `logs/training_metrics.json` for training curves
   - Review W&B project for detailed metrics
   - Examine audit queries and responses

2. **Fine-tune Model**
   - Adjust hyperparameters based on training results
   - Increase `num_epochs` if validation accuracy still improving
   - Modify `learning_rate` if loss doesn't converge

3. **Iterate on Data**
   - Run audit queries to identify data quality issues
   - Collect more data if dataset is too small
   - Re-annotate problematic images if needed

4. **Deploy Model**
   - Load best model: `torch.load('models/best_model.pth')`
   - Use for inference on new images
   - Integrate into production pipeline

### API Reference

For programmatic usage of individual components:

```python
# Data Collection
from src.collect_and_annotate import run_pipeline
coco_path = await run_pipeline(search_queries=[...])

# Model Training
from src.train import Trainer, TrainingConfig
config = TrainingConfig.from_yaml('config.yaml')
trainer = Trainer(config)
model_path, metrics = trainer.train()

# Dataset Auditing
from src.llm_auditor import DatasetAuditor
auditor = DatasetAuditor(coco_path='data/annotations/instances.json')
response = auditor.query("What is my dataset quality?")
```

See individual module documentation for more details.

### Contributing

To extend the pipeline:

1. Add new stages in `run_pipeline.py`
2. Create configuration sections in `config.yaml`
3. Add command-line arguments for new parameters
4. Update this README with new features

### License

See main project README for license information.
