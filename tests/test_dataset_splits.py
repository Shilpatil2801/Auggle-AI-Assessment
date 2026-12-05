"""
Unit and property-based tests for dataset split generation (create_splits function).

Tests validate:
- FR2: Dataset Preparation & PyTorch Integration - train/val/test splits from data/splits/
- FR7: Reproducibility & Logging - fixed random seeds enable identical results
- CP2: Dataset Split Integrity - no image appears in multiple splits
"""

import json
import tempfile
from pathlib import Path

import pytest
import numpy as np
from hypothesis import given, strategies as st, settings
from src.dataset import create_splits


class TestCreateSplitsBasic:
    """Test create_splits() with basic valid inputs."""

    def test_create_splits_basic(self):
        """Test basic split creation with valid COCO JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            # Create COCO JSON
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 101)  # 100 images
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            # Create splits
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            # Verify output structure
            assert isinstance(result, dict)
            assert set(result.keys()) == {"train", "val", "test"}
            assert all(isinstance(v, list) for v in result.values())
            
            # Verify split files exist
            assert (splits_dir / "train.txt").exists()
            assert (splits_dir / "val.txt").exists()
            assert (splits_dir / "test.txt").exists()

    def test_split_ratios(self):
        """Test that split ratios are approximately 70/15/15."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            # Create COCO JSON with 100 images
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 101)
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            # With 100 images: train=70, val=15, test=15
            assert len(result["train"]) == 70
            assert len(result["val"]) == 15
            assert len(result["test"]) == 15

    def test_split_files_format(self):
        """Test that split files have correct format (one ID per line)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 21)  # 20 images
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            create_splits(coco_path, splits_dir)
            
            # Read and verify train.txt format
            train_content = (splits_dir / "train.txt").read_text()
            train_ids = [int(line.strip()) for line in train_content.strip().split("\n")]
            assert len(train_ids) > 0
            assert all(isinstance(id, int) for id in train_ids)
            assert all(1 <= id <= 20 for id in train_ids)


class TestCreateSplitsReproducibility:
    """Test reproducibility with fixed random seed (FR7)."""

    def test_reproducibility_with_fixed_seed(self):
        """Test that same seed produces same splits (FR7: Reproducibility)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 51)  # 50 images
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            # Create splits twice with same seed
            splits_dir1 = tmpdir / "splits1"
            result1 = create_splits(coco_path, splits_dir1, seed=42)
            
            splits_dir2 = tmpdir / "splits2"
            result2 = create_splits(coco_path, splits_dir2, seed=42)
            
            # Verify same splits were created
            assert result1["train"] == result2["train"]
            assert result1["val"] == result2["val"]
            assert result1["test"] == result2["test"]

    def test_different_seeds_produce_different_splits(self):
        """Test that different seeds produce different splits."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 101)  # 100 images
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            # Create splits with different seeds
            splits_dir1 = tmpdir / "splits1"
            result1 = create_splits(coco_path, splits_dir1, seed=42)
            
            splits_dir2 = tmpdir / "splits2"
            result2 = create_splits(coco_path, splits_dir2, seed=123)
            
            # Different seeds should produce different splits (with high probability)
            assert result1["train"] != result2["train"]


class TestCreateSplitsSplitIntegrity:
    """Test split integrity - no overlap between splits (CP2 correctness property)."""

    def test_no_overlap_between_splits(self):
        """**Validates: FR2, CP2** - No image appears in multiple splits."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 201)  # 200 images
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            train_set = set(result["train"])
            val_set = set(result["val"])
            test_set = set(result["test"])
            
            # CP2: No overlap between splits
            assert len(train_set & val_set) == 0, "Train and val sets overlap"
            assert len(train_set & test_set) == 0, "Train and test sets overlap"
            assert len(val_set & test_set) == 0, "Val and test sets overlap"

    def test_all_images_covered(self):
        """**Validates: FR2** - All images are assigned to exactly one split."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            num_images = 100
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, num_images + 1)
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            # All images should be covered exactly once
            all_assigned = set(result["train"]) | set(result["val"]) | set(result["test"])
            assert len(all_assigned) == num_images
            assert all_assigned == set(range(1, num_images + 1))


class TestCreateSplitsEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_very_small_dataset(self):
        """Test split creation with minimal dataset (3 images)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": 1, "file_name": "img_001.jpg", "width": 640, "height": 480},
                    {"id": 2, "file_name": "img_002.jpg", "width": 640, "height": 480},
                    {"id": 3, "file_name": "img_003.jpg", "width": 640, "height": 480},
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            # Should handle rounding gracefully
            total = len(result["train"]) + len(result["val"]) + len(result["test"])
            assert total == 3

    def test_single_image_dataset(self):
        """Test split creation with single image."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": 1, "file_name": "img_001.jpg", "width": 640, "height": 480},
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            total = len(result["train"]) + len(result["val"]) + len(result["test"])
            assert total == 1

    def test_empty_dataset(self):
        """Test split creation with empty dataset (no images)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            assert len(result["train"]) == 0
            assert len(result["val"]) == 0
            assert len(result["test"]) == 0

    def test_custom_split_ratios(self):
        """Test split creation with custom ratios."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 101)  # 100 images
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            # Custom ratios: 80/10/10
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir, train_ratio=0.80, val_ratio=0.10)
            
            assert len(result["train"]) == 80
            assert len(result["val"]) == 10
            assert len(result["test"]) == 10


class TestCreateSplitsFileOutput:
    """Test file output and format validation."""

    def test_output_directory_creation(self):
        """Test that output directory is created if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 21)
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            # Non-existent directory
            splits_dir = tmpdir / "nested" / "splits"
            assert not splits_dir.exists()
            
            create_splits(coco_path, splits_dir)
            
            assert splits_dir.exists()
            assert (splits_dir / "train.txt").exists()
            assert (splits_dir / "val.txt").exists()
            assert (splits_dir / "test.txt").exists()

    def test_file_content_matches_dict_output(self):
        """Test that written files match the returned dictionary."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, 51)  # 50 images
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            # Read files and verify content matches
            train_file = (splits_dir / "train.txt").read_text().strip().split("\n")
            val_file = (splits_dir / "val.txt").read_text().strip().split("\n")
            test_file = (splits_dir / "test.txt").read_text().strip().split("\n")
            
            train_ids = [int(x) for x in train_file if x]
            val_ids = [int(x) for x in val_file if x]
            test_ids = [int(x) for x in test_file if x]
            
            assert train_ids == result["train"]
            assert val_ids == result["val"]
            assert test_ids == result["test"]


class TestCreateSplitsPropertyBased:
    """Property-based tests using Hypothesis."""

    @given(
        num_images=st.integers(min_value=1, max_value=1000),
        seed_value=st.integers(min_value=0, max_value=2**31 - 1)
    )
    @settings(max_examples=50)
    def test_property_all_images_covered(self, num_images, seed_value):
        """**Validates: FR2** - All images are covered exactly once."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, num_images + 1)
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir, seed=seed_value)
            
            # All images must be covered exactly once
            all_assigned = set(result["train"]) | set(result["val"]) | set(result["test"])
            assert len(all_assigned) == num_images
            assert all_assigned == set(range(1, num_images + 1))

    @given(num_images=st.integers(min_value=1, max_value=1000))
    @settings(max_examples=50)
    def test_property_no_split_overlap(self, num_images):
        """**Validates: CP2** - No image appears in multiple splits."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, num_images + 1)
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(coco_path, splits_dir)
            
            train_set = set(result["train"])
            val_set = set(result["val"])
            test_set = set(result["test"])
            
            # CP2: No overlap
            assert len(train_set & val_set) == 0
            assert len(train_set & test_set) == 0
            assert len(val_set & test_set) == 0

    @given(
        num_images=st.integers(min_value=1, max_value=500),
        train_ratio=st.floats(min_value=0.5, max_value=0.95),
        val_ratio=st.floats(min_value=0.01, max_value=0.3)
    )
    @settings(max_examples=30)
    def test_property_split_ratios_approximate(self, num_images, train_ratio, val_ratio):
        """**Validates: FR2** - Split ratios are approximately as requested."""
        # Ensure ratios sum to <= 1.0
        if train_ratio + val_ratio > 1.0:
            val_ratio = 1.0 - train_ratio - 0.01
        
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            coco_data = {
                "info": {"description": "Test Dataset"},
                "licenses": [],
                "images": [
                    {"id": i, "file_name": f"img_{i:03d}.jpg", "width": 640, "height": 480}
                    for i in range(1, num_images + 1)
                ],
                "annotations": [],
                "categories": [{"id": 1, "name": "test", "supercategory": "test"}]
            }
            
            coco_path = tmpdir / "coco.json"
            coco_path.write_text(json.dumps(coco_data))
            
            splits_dir = tmpdir / "splits"
            result = create_splits(
                coco_path, splits_dir,
                train_ratio=train_ratio,
                val_ratio=val_ratio
            )
            
            total = num_images
            expected_train = int(total * train_ratio)
            expected_val = int(total * val_ratio)
            
            # Allow for rounding differences (at most 1 image off)
            assert abs(len(result["train"]) - expected_train) <= 1
            assert abs(len(result["val"]) - expected_val) <= 1
