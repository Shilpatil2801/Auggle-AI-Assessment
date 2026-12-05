# Test Fixtures

This directory contains test fixtures for unit and integration tests.

## Contents

### 1. `sample_coco.json`
Sample COCO dataset with:
- **10 images** with varying dimensions (640x480, 800x600, 1024x768, 960x720)
- **30 annotations** (bounding boxes for robotic arms)
- **1 category** (industrial_robotic_arm)
- Complete COCO JSON schema with info, licenses, images, annotations, and categories

**Usage**: Import this fixture in tests that need COCO dataset structure validation.

**Example**:
```python
import json
from pathlib import Path

fixture_path = Path(__file__).parent / "sample_coco.json"
with open(fixture_path) as f:
    coco_data = json.load(f)
```

### 2. `images/` Directory
10 test images for dataset loading tests:
- `test_image_001.jpg` through `test_image_010.jpg`
- Dimensions match the sample_coco.json annotations
- Size: ~2.4 MB total (average 240 KB per image)
- Format: Valid JPEG files with random pixel data and drawn rectangles

**Usage**: Reference image paths in tests for DataLoader and preprocessing tests.

**Example**:
```python
from pathlib import Path

fixture_dir = Path(__file__).parent / "images"
image_path = fixture_dir / "test_image_001.jpg"
```

### 3. `sample_training_metrics.json`
Sample training metrics with:
- **5 epochs** of training data
- **Metadata** including model config, batch size, optimizer settings
- **Loss components** (bbox_loss, iou_loss, cls_loss, total_loss)
- **Summary statistics** (best epoch, loss reduction, training time)
- **Best model config** (checkpoint path, final metrics)

**Usage**: Use this fixture in tests for LLM auditor and metrics analysis.

**Example**:
```python
import json
from pathlib import Path

metrics_path = Path(__file__).parent / "sample_training_metrics.json"
with open(metrics_path) as f:
    metrics = json.load(f)
```

## Fixture Specifications

### Image Specifications
| Image | Dimensions | Annotations |
|-------|-----------|---|
| test_image_001.jpg | 640×480 | 3 bboxes |
| test_image_002.jpg | 800×600 | 4 bboxes |
| test_image_003.jpg | 640×480 | 2 bboxes |
| test_image_004.jpg | 1024×768 | 3 bboxes |
| test_image_005.jpg | 640×480 | 3 bboxes |
| test_image_006.jpg | 800×600 | 3 bboxes |
| test_image_007.jpg | 640×480 | 2 bboxes |
| test_image_008.jpg | 960×720 | 3 bboxes |
| test_image_009.jpg | 640×480 | 2 bboxes |
| test_image_010.jpg | 800×600 | 3 bboxes |

### COCO Statistics
- Total images: 10
- Total annotations: 30
- Annotations per image: 2-4
- Bounding box area range: 13,950 - 55,000 pixels
- Category: industrial_robotic_arm

### Training Metrics Statistics
- Number of epochs: 5
- Initial training loss: 2.4532
- Final training loss: 1.4567
- Loss reduction: 40.6%
- Best validation loss: 1.5234 (at epoch 4)
- Training time: ~1245.5 seconds

## Test Coverage

These fixtures enable testing of:
- COCO JSON validation and parsing
- Dataset loading and preprocessing
- Batch collation and multi-worker loading
- PyTorch Dataset interface
- Annotation visualization
- Training metrics analysis
- LLM auditor tools (dataset quality, model performance)
- Vector DB retrieval and embedding generation

## Notes

- All fixture files are stored in this directory for easy reference by tests
- Fixtures use realistic data dimensions and distributions
- Images contain some random variation to test robustness
- JSON files follow strict COCO format for format validation testing
- Fixtures are version-controlled and stable for reproducible testing
