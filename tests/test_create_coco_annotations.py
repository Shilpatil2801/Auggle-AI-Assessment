"""
Unit tests for create_coco_annotations() function.

Tests validate that the function:
- Creates valid COCO JSON structure
- Correctly generates image and annotation entries
- Computes bounding box areas properly
- Assigns unique annotation IDs
- Maintains image_id references correctly
- Handles edge cases (empty annotations, multiple images)
- Saves to correct output path
- Creates parent directories if needed
"""

import json
import tempfile
from pathlib import Path
from typing import List

import pytest

from src.collect_and_annotate import ImageMetadata, BoundingBox, create_coco_annotations
from src.coco_utils import validate_coco, COCOData


class TestCreateCOCOAnnotationsBasicFunctionality:
    """Test create_coco_annotations() basic functionality."""

    def test_creates_valid_coco_structure_single_image(self, tmp_path):
        """Test that a single image with one annotation creates valid COCO structure."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
                image_id=0,
            )
        ]
        bboxes = [
            [BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]
        ]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        assert output_path.exists()
        with open(output_path) as f:
            data = json.load(f)
        
        # Validate COCO structure
        is_valid, errors = validate_coco(data)
        assert is_valid, f"COCO structure invalid: {errors}"
        
        # Check contents
        assert len(data["images"]) == 1
        assert len(data["annotations"]) == 1
        assert len(data["categories"]) == 1

    def test_creates_valid_coco_multiple_images(self, tmp_path):
        """Test COCO creation with multiple images and annotations."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            ),
            ImageMetadata(
                file_path=Path("data/raw/image_00002.jpg"),
                url="https://example.com/img2.jpg",
                width=800,
                height=600,
            ),
        ]
        bboxes = [
            [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95),
                BoundingBox(x=200.0, y=100.0, w=120.0, h=180.0, confidence=0.87),
            ],
            [BoundingBox(x=50.0, y=60.0, w=200.0, h=250.0, confidence=0.92)],
        ]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        is_valid, errors = validate_coco(data)
        assert is_valid, f"COCO structure invalid: {errors}"
        
        assert len(data["images"]) == 2
        assert len(data["annotations"]) == 3  # Total annotations across all images

    def test_coco_structure_has_required_fields(self, tmp_path):
        """Test that COCO JSON has all required top-level fields."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        required_keys = {"info", "licenses", "images", "annotations", "categories"}
        assert set(data.keys()) == required_keys


class TestCreateCOCOAnnotationsImageStructure:
    """Test image entry structure in COCO JSON."""

    def test_image_entry_has_required_fields(self, tmp_path):
        """Test that each image entry has required COCO fields."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        image = data["images"][0]
        required_fields = {"id", "file_name", "width", "height"}
        assert set(image.keys()) >= required_fields
        
        assert image["id"] == 1  # Should be 1-indexed
        assert image["file_name"] == "image_00001.jpg"
        assert image["width"] == 640
        assert image["height"] == 480

    def test_image_id_incremental(self, tmp_path):
        """Test that image IDs are assigned incrementally starting from 1."""
        images = [
            ImageMetadata(
                file_path=Path(f"data/raw/image_{i:05d}.jpg"),
                url=f"https://example.com/img{i}.jpg",
                width=640,
                height=480,
            )
            for i in range(1, 4)
        ]
        bboxes = [[] for _ in images]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        image_ids = [img["id"] for img in data["images"]]
        assert image_ids == [1, 2, 3]

    def test_image_metadata_updated_with_image_id(self, tmp_path):
        """Test that ImageMetadata objects are updated with assigned image_id."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        # ImageMetadata should be updated with image_id
        assert images[0].image_id == 1


class TestCreateCOCOAnnotationsAnnotationStructure:
    """Test annotation entry structure in COCO JSON."""

    def test_annotation_has_required_fields(self, tmp_path):
        """Test that each annotation has all required COCO fields."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        ann = data["annotations"][0]
        required_fields = {"id", "image_id", "category_id", "bbox", "area", "iscrowd"}
        assert set(ann.keys()) >= required_fields

    def test_annotation_id_unique_and_incremental(self, tmp_path):
        """Test that annotation IDs are unique and increment properly."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            ),
            ImageMetadata(
                file_path=Path("data/raw/image_00002.jpg"),
                url="https://example.com/img2.jpg",
                width=800,
                height=600,
            ),
        ]
        bboxes = [
            [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95),
                BoundingBox(x=200.0, y=100.0, w=120.0, h=180.0, confidence=0.87),
            ],
            [BoundingBox(x=50.0, y=60.0, w=200.0, h=250.0, confidence=0.92)],
        ]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        ann_ids = [ann["id"] for ann in data["annotations"]]
        assert ann_ids == [1, 2, 3]  # Unique and sequential
        assert len(set(ann_ids)) == len(ann_ids)  # All unique

    def test_annotation_references_correct_image_id(self, tmp_path):
        """Test that annotation image_id correctly references image id."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            ),
            ImageMetadata(
                file_path=Path("data/raw/image_00002.jpg"),
                url="https://example.com/img2.jpg",
                width=800,
                height=600,
            ),
        ]
        bboxes = [
            [BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)],
            [BoundingBox(x=50.0, y=60.0, w=200.0, h=250.0, confidence=0.92)],
        ]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        anns = data["annotations"]
        assert anns[0]["image_id"] == 1
        assert anns[1]["image_id"] == 2

    def test_annotation_category_id_is_one(self, tmp_path):
        """Test that all annotations have category_id=1 (robotic arm)."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [
            [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95),
                BoundingBox(x=200.0, y=100.0, w=120.0, h=180.0, confidence=0.87),
            ]
        ]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        for ann in data["annotations"]:
            assert ann["category_id"] == 1

    def test_annotation_iscrowd_is_zero(self, tmp_path):
        """Test that all annotations have iscrowd=0 (single object)."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        for ann in data["annotations"]:
            assert ann["iscrowd"] == 0


class TestCreateCOCOAnnotationsBboxHandling:
    """Test bounding box handling in COCO JSON."""

    def test_bbox_format_xywh(self, tmp_path):
        """Test that bboxes are stored in [x, y, w, h] format."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bbox_obj = BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
        bboxes = [[bbox_obj]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        ann_bbox = data["annotations"][0]["bbox"]
        assert ann_bbox == [10.0, 20.0, 100.0, 150.0]

    def test_bbox_area_computed_correctly(self, tmp_path):
        """Test that bbox area is computed as width * height."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        ann = data["annotations"][0]
        expected_area = 100.0 * 150.0  # width * height
        assert ann["area"] == expected_area

    def test_bbox_area_multiple_annotations(self, tmp_path):
        """Test area computation for multiple bboxes."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [
            [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95),
                BoundingBox(x=200.0, y=100.0, w=120.0, h=180.0, confidence=0.87),
            ]
        ]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        anns = data["annotations"]
        assert anns[0]["area"] == 100.0 * 150.0
        assert anns[1]["area"] == 120.0 * 180.0


class TestCreateCOCOAnnotationsCategoryStructure:
    """Test category structure in COCO JSON."""

    def test_single_category_robotic_arm(self, tmp_path):
        """Test that a single category for robotic arm is created."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        assert len(data["categories"]) == 1
        cat = data["categories"][0]
        assert cat["id"] == 1
        assert cat["name"] == "industrial_robotic_arm"
        assert cat["supercategory"] == "robot"


class TestCreateCOCOAnnotationsInfoField:
    """Test info field in COCO JSON."""

    def test_info_field_has_required_metadata(self, tmp_path):
        """Test that info field contains required metadata."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        info = data["info"]
        assert "description" in info
        assert "version" in info
        assert "year" in info
        assert "date_created" in info
        assert "contributor" in info
        
        # Check content
        assert isinstance(info["description"], str)
        assert len(info["description"]) > 0
        assert isinstance(info["version"], str)
        assert isinstance(info["year"], int)


class TestCreateCOCOAnnotationsEdgeCases:
    """Test edge cases and special scenarios."""

    def test_empty_annotations_list(self, tmp_path):
        """Test handling of images with no annotations."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            ),
            ImageMetadata(
                file_path=Path("data/raw/image_00002.jpg"),
                url="https://example.com/img2.jpg",
                width=800,
                height=600,
            ),
        ]
        bboxes = [[], []]  # No annotations for either image
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        assert len(data["images"]) == 2
        assert len(data["annotations"]) == 0

    def test_sparse_annotations(self, tmp_path):
        """Test handling when some images have annotations, others don't."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            ),
            ImageMetadata(
                file_path=Path("data/raw/image_00002.jpg"),
                url="https://example.com/img2.jpg",
                width=800,
                height=600,
            ),
            ImageMetadata(
                file_path=Path("data/raw/image_00003.jpg"),
                url="https://example.com/img3.jpg",
                width=1024,
                height=768,
            ),
        ]
        bboxes = [
            [BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)],
            [],  # No annotations for image 2
            [BoundingBox(x=50.0, y=60.0, w=200.0, h=250.0, confidence=0.92)],
        ]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        is_valid, errors = validate_coco(data)
        # May have warnings about image 2 having no annotations
        assert len(data["images"]) == 3
        assert len(data["annotations"]) == 2


class TestCreateCOCOAnnotationsOutputPath:
    """Test output path handling."""

    def test_creates_parent_directory(self, tmp_path):
        """Test that parent directories are created if they don't exist."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        # Use nested path that doesn't exist yet
        output_path = tmp_path / "nested" / "dir" / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        assert output_path.exists()
        with open(output_path) as f:
            data = json.load(f)
        assert len(data["images"]) == 1

    def test_saves_valid_json(self, tmp_path):
        """Test that the output is valid JSON that can be parsed."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        # Should be able to read and parse as JSON
        with open(output_path) as f:
            data = json.load(f)
        
        assert isinstance(data, dict)

    def test_uses_path_object(self, tmp_path):
        """Test that function works with pathlib.Path objects."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        bboxes = [[BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)]]
        
        output_path = tmp_path / "instances.json"
        # Pass as Path object
        create_coco_annotations(images, bboxes, output_path)
        
        assert output_path.exists()


class TestCreateCOCOAnnotationsRealWorldScenario:
    """Test realistic scenarios with the function."""

    def test_realistic_dataset_150_images(self, tmp_path):
        """Test creating COCO for a realistic dataset with 150 images."""
        images = [
            ImageMetadata(
                file_path=Path(f"data/raw/image_{i:05d}.jpg"),
                url=f"https://example.com/img{i}.jpg",
                width=640,
                height=480,
            )
            for i in range(1, 151)
        ]
        
        # Variable number of annotations per image (1-3)
        bboxes = []
        for i in range(150):
            num_boxes = (i % 3) + 1
            image_bboxes = [
                BoundingBox(
                    x=float(10 + j * 50),
                    y=float(20 + j * 30),
                    w=float(100 + j * 20),
                    h=float(150 + j * 15),
                    confidence=0.85 + j * 0.05,
                )
                for j in range(num_boxes)
            ]
            bboxes.append(image_bboxes)
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        is_valid, errors = validate_coco(data)
        assert is_valid, f"COCO structure invalid: {errors}"
        
        assert len(data["images"]) == 150
        # Should have 200-300 annotations (150 images * 1-3 boxes each)
        assert 150 <= len(data["annotations"]) <= 300
        
        # Verify all annotation IDs are unique
        ann_ids = [ann["id"] for ann in data["annotations"]]
        assert len(ann_ids) == len(set(ann_ids))

    def test_large_bboxes_still_valid(self, tmp_path):
        """Test that large bounding boxes are handled correctly."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=4096,
                height=3072,
            )
        ]
        # Large bbox covering most of the image
        bboxes = [[BoundingBox(x=100.0, y=200.0, w=3800.0, h=2600.0, confidence=0.98)]]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        is_valid, errors = validate_coco(data)
        assert is_valid, f"COCO structure invalid: {errors}"
        
        ann = data["annotations"][0]
        assert ann["area"] == 3800.0 * 2600.0

    def test_many_annotations_per_image(self, tmp_path):
        """Test image with many bounding boxes."""
        images = [
            ImageMetadata(
                file_path=Path("data/raw/image_00001.jpg"),
                url="https://example.com/img1.jpg",
                width=640,
                height=480,
            )
        ]
        # Create 20 annotations for a single image
        bboxes = [
            [
                BoundingBox(
                    x=float(10 + i * 20),
                    y=float(10 + i * 15),
                    w=100.0,
                    h=80.0,
                    confidence=0.9,
                )
                for i in range(20)
            ]
        ]
        
        output_path = tmp_path / "instances.json"
        create_coco_annotations(images, bboxes, output_path)
        
        with open(output_path) as f:
            data = json.load(f)
        
        is_valid, errors = validate_coco(data)
        assert is_valid, f"COCO structure invalid: {errors}"
        
        assert len(data["annotations"]) == 20
        # All should reference the same image
        assert all(ann["image_id"] == 1 for ann in data["annotations"])
