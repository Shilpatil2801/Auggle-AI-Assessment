# Quick Start Guide - Industrial Robotic Arm Detection Pipeline

## 30-Second Setup

```bash
# 1. Navigate to project
cd /path/to/auggleai/augle_ai_assignment

# 2. Run the complete pipeline
python examples/run_pipeline.py --config config.yaml

# 3. Wait for completion and check outputs
# - models/best_model.pth → Trained model
# - logs/training_metrics.json → Metrics
# - See console output for audit responses
```

## Common Commands

### Run Everything
```bash
python examples/run_pipeline.py --config config.yaml
```

### Skip Collection (Use Existing Data)
```bash
python examples/run_pipeline.py --config config.yaml --skip-collection
```

### Skip Training (Collect & Audit Only)
```bash
python examples/run_pipeline.py --config config.yaml --skip-training
```

### Only Audit
```bash
python examples/run_pipeline.py --config config.yaml --skip-collection --skip-training
```

### Custom Settings
```bash
# Different random seed
python examples/run_pipeline.py --config config.yaml --seed 123

# Use GPU with large batch size
python examples/run_pipeline.py --config config.yaml --device cuda --batch-size 64

# Use CPU with small batch size
python examples/run_pipeline.py --config config.yaml --device cpu --batch-size 8

# Custom learning rate
python examples/run_pipeline.py --config config.yaml --lr 0.0001

# Debug logging
python examples/run_pipeline.py --config config.yaml --log-level DEBUG
```

## Expected Output

### Stage 1: Collection
```
======================================================================
STAGE 1: DATA COLLECTION & ANNOTATION
======================================================================
Search queries: ['industrial robotic arm', 'manufacturing robot arm', ...]
Minimum images: 150
Device: cuda
Confidence threshold: 0.35

Starting web scraping and annotation...
✓ Data collection completed successfully!
  - Total images: 157
  - Total annotations: 342
  - Annotations file: data/annotations/instances.json
```

### Stage 2: Training
```
======================================================================
STAGE 2: MODEL TRAINING
======================================================================
Device: cuda
Batch size: 32
Learning rate: 0.001
Epochs: 50
Early stopping patience: 10

Initializing trainer...
Starting training loop...
Epoch 1/50: Train Loss: 2.3451, Val Acc: 0.4231
Epoch 2/50: Train Loss: 1.8932, Val Acc: 0.5123
...
✓ Model training completed successfully!
  - Best model saved to: models/best_model.pth
  - Final validation accuracy: 0.7234
  - Training metrics logged to: logs/training_metrics.json
```

### Stage 3: Auditing
```
======================================================================
STAGE 3: DATASET AUDITING WITH LLM
======================================================================
LLM Provider: openai
Embedding model: sentence-transformers/all-MiniLM-L6-v2
Vector DB type: faiss

Initializing LLM auditor...
✓ Auditor initialized successfully!

Running example audit queries...
----------------------------------------------------------------------

Query 1: What is the overall quality of my dataset?
Processing...
Response:
Your dataset shows good overall quality with 342 valid annotations...

Query 2: Are there any performance issues with my model?
...

✓ Dataset auditing completed!
```

## File Structure After Execution

```
auggleai/augle_ai_assignment/
├── config.yaml                    # Configuration (edit to customize)
├── examples/
│   ├── run_pipeline.py            # Main script
│   ├── README.md                  # Detailed documentation
│   ├── PIPELINE_GUIDE.md          # Comprehensive guide
│   └── QUICKSTART.md              # This file
│
├── data/
│   ├── raw/
│   │   ├── image_1.jpg
│   │   ├── image_2.jpg
│   │   └── ... (150+ images)
│   ├── annotations/
│   │   └── instances.json         # COCO format
│   └── splits/
│       ├── train_indices.json
│       ├── val_indices.json
│       └── test_indices.json
│
├── models/
│   └── best_model.pth             # YOUR TRAINED MODEL
│
├── logs/
│   └── training_metrics.json      # Training data
│
└── outputs/
    ├── plots/                     # Visualizations
    └── predictions/               # Inference results
```

## Troubleshooting

### "Config file not found"
```bash
# Make sure config.yaml exists
ls config.yaml

# Or specify full path
python examples/run_pipeline.py --config /full/path/to/config.yaml
```

### "Module not found"
```bash
# Make sure you're in project root
cd /path/to/auggleai/augle_ai_assignment
python examples/run_pipeline.py --config config.yaml
```

### "CUDA out of memory"
```bash
# Use CPU or smaller batch size
python examples/run_pipeline.py --config config.yaml \
  --device cpu --batch-size 8
```

### "LLM API error"
```bash
# Set LLM key first
export OPENAI_API_KEY="sk-..."

# Then run
python examples/run_pipeline.py --config config.yaml

# Or skip auditing
python examples/run_pipeline.py --config config.yaml --skip-audit
```

## Next Steps

1. **Review Results**
   - Check `logs/training_metrics.json`
   - View training curves
   - Read LLM audit responses

2. **Fine-tune**
   - Try different hyperparameters
   - Collect more data if needed
   - Re-annotate problematic samples

3. **Deploy**
   - Load `models/best_model.pth`
   - Create inference API
   - Deploy to production

## Command Reference

```
python examples/run_pipeline.py [OPTIONS]

Options:
  --config CONFIG           Config file (default: config.yaml)
  --skip-collection         Skip data collection
  --skip-training           Skip model training
  --skip-audit              Skip dataset auditing
  --seed SEED               Random seed (default: 42)
  --device {cuda,cpu}       Compute device
  --batch-size SIZE         Batch size
  --lr RATE                 Learning rate
  --log-level {DEBUG,INFO,WARNING,ERROR}  Logging level
  --help                    Show this help message
```

## Example Workflows

### Workflow 1: Quick Test (5 minutes)
```bash
# Edit config.yaml: set min_images=20, num_epochs=5
python examples/run_pipeline.py --config config.yaml
```

### Workflow 2: Full Pipeline (1 hour)
```bash
# Use defaults
python examples/run_pipeline.py --config config.yaml
```

### Workflow 3: Hyperparameter Search (30 minutes)
```bash
# Run multiple times with different settings
python examples/run_pipeline.py --config config.yaml --skip-collection --lr 0.0001
python examples/run_pipeline.py --config config.yaml --skip-collection --lr 0.001
python examples/run_pipeline.py --config config.yaml --skip-collection --lr 0.0005
```

### Workflow 4: Data Analysis Only (10 minutes)
```bash
# Skip training, focus on data
python examples/run_pipeline.py --config config.yaml --skip-training
```

## Performance Tips

### Faster Training
```bash
# Use GPU
python examples/run_pipeline.py --config config.yaml --device cuda

# Increase batch size
python examples/run_pipeline.py --config config.yaml --batch-size 64
```

### Lower Memory Usage
```bash
# Reduce batch size
python examples/run_pipeline.py --config config.yaml --batch-size 8

# Use CPU
python examples/run_pipeline.py --config config.yaml --device cpu
```

## Support

For more details:
- **Full Guide**: Read `examples/PIPELINE_GUIDE.md`
- **Quick Reference**: Read `examples/README.md`
- **Help Text**: `python examples/run_pipeline.py --help`

## Success Checklist

- [ ] config.yaml exists in project root
- [ ] Python 3.8+ installed
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] LLM API key set (if using audit stage)
- [ ] Enough disk space (1GB+ for data)
- [ ] GPU available (optional, but speeds up training)

## Common Questions

**Q: Can I run stages separately?**  
A: Yes! Use `--skip-collection`, `--skip-training`, or `--skip-audit`.

**Q: How long does it take?**  
A: ~30-60 minutes total (10-20 min collection, 15-30 min training, 2-5 min audit).

**Q: Can I use a different LLM provider?**  
A: Yes! Edit config.yaml: `llm_provider: "anthropic"` or `"ollama"`.

**Q: What if training is too slow?**  
A: Use `--device cuda` to run on GPU, or increase `--batch-size`.

**Q: Can I customize hyperparameters?**  
A: Yes! Either edit config.yaml or use command-line flags.

## Getting Help

```bash
# Show all available options
python examples/run_pipeline.py --help

# Run with debug logging
python examples/run_pipeline.py --config config.yaml --log-level DEBUG

# Check script documentation
python -c "import sys; sys.path.insert(0, 'examples'); import run_pipeline; help(run_pipeline.main)"
```

---

**Ready?** Run your first pipeline now:
```bash
python examples/run_pipeline.py --config config.yaml
```
