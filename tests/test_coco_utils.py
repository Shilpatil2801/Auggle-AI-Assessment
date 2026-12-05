"""
Unit tests for COCO utilities module.

Tests validate_coco() function with various COCO JSON scenarios including:
- Valid COCO JSON structures
- Missing required keys
- Invalid image ID references
- Invalid category ID references
- Invalid bounding box areas (CP1 requirement)
- Negative bbox coordinates
- Images without annotations

Also tests convert_bbox_format() with various format conversions and transformations.
Tests compute_annotation_statistics() for comprehensive annotation statistics computation.
"""

import pytest
import numpy as np
from src.coco_utils import validate_coco, COCOData, convert_bbox_format, compute_annotation_statistics


class TestValidateCOCOBasicStructure:
    """Test validate_coco() with basic COCO structure validation."""

    def test_valid_coco_minimal(self):
        """Test that minimal valid COCO JSON passes validation."""
        data: COCOData = {
            "info": {"description": "Test dataset"},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_001.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0

    def test_missing_images_key(self):
        """Test that missing 'images' key is detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "annotations": [],
            "categories": []
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("Missing required key: 'images'" in str(e) for e in errors)

    def test_missing_annotations_key(self):
        """Test that missing 'annotations' key is detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [],
            "categories": []
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("Missing required key: 'annotations'" in str(e) for e in errors)

    def test_missing_categories_key(self):
        """Test that missing 'categories' key is detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [],
            "annotations": []
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("Missing required key: 'categories'" in str(e) for e in errors)

    def test_multiple_missing_keys(self):
        """Test that all missing required keys are reported."""
        data: COCOData = {
            "info": {},
            "licenses": []
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert len(errors) >= 3
        assert any("Missing required key: 'images'" in str(e) for e in errors)
        assert any("Missing required key: 'annotations'" in str(e) for e in errors)
        assert any("Missing required key: 'categories'" in str(e) for e in errors)


class TestValidateCOCOImageIDReferences:
    """Test validate_coco() with image ID reference validation."""

    def test_valid_image_id_references(self):
        """Test that valid image ID references pass validation."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480},
                {"id": 2, "file_name": "img_2.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 2,
                    "category_id": 1,
                    "bbox": [50.0, 60.0, 100.0, 120.0],
                    "area": 12000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0

    def test_invalid_image_id_reference(self):
        """Test that invalid image ID references are detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 999,  # Non-existent image ID
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("unknown image_id=999" in str(e) for e in errors)

    def test_multiple_invalid_image_ids(self):
        """Test that multiple invalid image ID references are all detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 999,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 888,
                    "category_id": 1,
                    "bbox": [50.0, 60.0, 100.0, 120.0],
                    "area": 12000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        errors_str = str(errors)
        assert "unknown image_id=999" in errors_str
        assert "unknown image_id=888" in errors_str


class TestValidateCOCOCategoryIDReferences:
    """Test validate_coco() with category ID reference validation."""

    def test_valid_category_id_references(self):
        """Test that valid category ID references pass validation."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0

    def test_invalid_category_id_reference(self):
        """Test that invalid category ID references are detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 999,  # Non-existent category ID
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("unknown category_id=999" in str(e) for e in errors)

    def test_multiple_categories(self):
        """Test validation with multiple categories."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 2,
                    "bbox": [200.0, 100.0, 100.0, 150.0],
                    "area": 15000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"},
                {"id": 2, "name": "gripper", "supercategory": "robot_part"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0


class TestValidateCOCOBoundingBoxValidity:
    """Test validate_coco() with bounding box validity checks (CP1 requirement)."""

    def test_valid_bbox_positive_area(self):
        """Test that bounding boxes with positive area pass validation (CP1)."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.5, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0

    def test_zero_width_bbox(self):
        """Test that bounding boxes with zero width are rejected (CP1 violation)."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 0.0, 200.0],  # Zero width
                    "area": 0.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("non-positive area" in str(e) or "non-positive dimensions" in str(e) for e in errors)

    def test_zero_height_bbox(self):
        """Test that bounding boxes with zero height are rejected (CP1 violation)."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 0.0],  # Zero height
                    "area": 0.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("non-positive" in str(e) for e in errors)

    def test_negative_width_bbox(self):
        """Test that bounding boxes with negative width are rejected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, -150.0, 200.0],  # Negative width
                    "area": -30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("non-positive" in str(e) for e in errors)

    def test_negative_coordinates(self):
        """Test that bounding boxes with negative top-left coordinates are rejected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [-10.0, 20.0, 150.0, 200.0],  # Negative x coordinate
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("negative top-left corner" in str(e) for e in errors)

    def test_malformed_bbox_too_few_values(self):
        """Test that malformed bboxes with too few values are detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0],  # Only 2 values instead of 4
                    "area": 0.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("malformed bbox" in str(e) for e in errors)

    def test_malformed_bbox_too_many_values(self):
        """Test that malformed bboxes with too many values are detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0, 50.0],  # 5 values instead of 4
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert any("malformed bbox" in str(e) for e in errors)

    def test_multiple_bbox_violations(self):
        """Test that multiple bbox violations are all detected."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 0.0, 200.0],  # Zero width
                    "area": 0.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 0.0],  # Zero height
                    "area": 0.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        assert len(errors) >= 2


class TestValidateCOCOImageAnnotationCoverage:
    """Test validate_coco() with image annotation coverage checks."""

    def test_all_images_have_annotations(self):
        """Test that all images with annotations pass validation."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480},
                {"id": 2, "file_name": "img_2.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 2,
                    "category_id": 1,
                    "bbox": [50.0, 60.0, 100.0, 120.0],
                    "area": 12000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0

    def test_image_without_annotations_warning(self):
        """Test that images without annotations generate warnings (not fatal errors)."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480},
                {"id": 2, "file_name": "img_2.jpg", "width": 640, "height": 480}  # No annotations
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        # Note: warnings should not make is_valid False
        assert is_valid is True
        assert any("WARNING" in str(e) and "no annotations" in str(e) for e in errors)

    def test_multiple_annotations_per_image(self):
        """Test that images with multiple annotations pass validation."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [200.0, 100.0, 100.0, 150.0],
                    "area": 15000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0


class TestValidateCOCOComplexScenarios:
    """Test validate_coco() with complex, realistic scenarios."""

    def test_valid_realistic_coco_dataset(self):
        """Test a realistic, valid COCO dataset with multiple images and categories."""
        data: COCOData = {
            "info": {
                "description": "Industrial Robotic Arms Dataset",
                "version": "1.0",
                "year": 2024
            },
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "images/img_001.jpg", "width": 1024, "height": 768},
                {"id": 2, "file_name": "images/img_002.jpg", "width": 1024, "height": 768},
                {"id": 3, "file_name": "images/img_003.jpg", "width": 1024, "height": 768}
            ],
            "annotations": [
                # Image 1: 2 robots
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [100.0, 150.0, 300.0, 400.0],
                    "area": 120000.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [500.0, 200.0, 250.0, 350.0],
                    "area": 87500.0,
                    "iscrowd": 0
                },
                # Image 2: 1 robot
                {
                    "id": 3,
                    "image_id": 2,
                    "category_id": 1,
                    "bbox": [150.0, 100.0, 400.0, 500.0],
                    "area": 200000.0,
                    "iscrowd": 0
                },
                # Image 3: 1 gripper (different category)
                {
                    "id": 4,
                    "image_id": 3,
                    "category_id": 2,
                    "bbox": [300.0, 300.0, 200.0, 150.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"},
                {"id": 2, "name": "gripper", "supercategory": "robot_part"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0

    def test_combined_errors_scenario(self):
        """Test a dataset with multiple different types of errors."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480},
                {"id": 2, "file_name": "img_2.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 999,  # Invalid image ID
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 999,  # Invalid category ID
                    "bbox": [50.0, 60.0, 100.0, 120.0],
                    "area": 12000.0,
                    "iscrowd": 0
                },
                {
                    "id": 3,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [100.0, 150.0, 0.0, 200.0],  # Zero width
                    "area": 0.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is False
        errors_str = str(errors)
        assert "unknown image_id=999" in errors_str
        assert "unknown category_id=999" in errors_str
        assert "non-positive" in errors_str or "Zero width" in errors_str

    def test_empty_annotations(self):
        """Test handling of datasets with no annotations."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        is_valid, errors = validate_coco(data)
        # This is valid, but should warn about image without annotations
        assert any("WARNING" in str(e) for e in errors)

    def test_empty_dataset(self):
        """Test handling of completely empty dataset."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": []
        }
        is_valid, errors = validate_coco(data)
        assert is_valid is True
        assert len(errors) == 0


class TestValidateCOCOReturnType:
    """Test that validate_coco() returns the correct tuple type."""

    def test_return_type_is_tuple(self):
        """Test that validate_coco() returns a tuple."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [{"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [{"id": 1, "name": "robotic_arm", "supercategory": "robot"}]
        }
        result = validate_coco(data)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_return_first_element_is_bool(self):
        """Test that first element of return is a boolean."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": []
        }
        is_valid, errors = validate_coco(data)
        assert isinstance(is_valid, bool)

    def test_return_second_element_is_list(self):
        """Test that second element of return is a list of strings."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [{"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 999,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 150.0, 200.0],
                    "area": 30000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [{"id": 1, "name": "robotic_arm", "supercategory": "robot"}]
        }
        is_valid, errors = validate_coco(data)
        assert isinstance(errors, list)
        assert all(isinstance(e, str) for e in errors)


class TestConvertBboxFormatBasicConversions:
    """Test convert_bbox_format() with basic format conversions."""

    def test_xywh_to_xyxy_single_bbox(self):
        """Test converting single bbox from xywh to xyxy format."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        result = convert_bbox_format(bbox, "xywh", "xyxy")
        expected = [10.0, 20.0, 160.0, 220.0]
        assert result == expected

    def test_xyxy_to_xywh_single_bbox(self):
        """Test converting single bbox from xyxy to xywh format."""
        bbox = [10.0, 20.0, 160.0, 220.0]
        result = convert_bbox_format(bbox, "xyxy", "xywh")
        expected = [10.0, 20.0, 150.0, 200.0]
        assert result == expected

    def test_xywh_to_cxcywh_single_bbox(self):
        """Test converting single bbox from xywh (top-left) to cxcywh (center) format."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        result = convert_bbox_format(bbox, "xywh", "cxcywh")
        # Center: (10 + 150/2, 20 + 200/2) = (85, 120)
        expected = [85.0, 120.0, 150.0, 200.0]
        assert result == expected

    def test_cxcywh_to_xywh_single_bbox(self):
        """Test converting single bbox from cxcywh (center) to xywh (top-left) format."""
        bbox = [85.0, 120.0, 150.0, 200.0]
        result = convert_bbox_format(bbox, "cxcywh", "xywh")
        # Top-left: (85 - 150/2, 120 - 200/2) = (10, 20)
        expected = [10.0, 20.0, 150.0, 200.0]
        assert result == expected

    def test_cxcywh_to_xyxy_single_bbox(self):
        """Test converting single bbox from cxcywh (center) to xyxy format."""
        bbox = [85.0, 120.0, 150.0, 200.0]
        result = convert_bbox_format(bbox, "cxcywh", "xyxy")
        # xyxy: [85-75, 120-100, 85+75, 120+100] = [10, 20, 160, 220]
        expected = [10.0, 20.0, 160.0, 220.0]
        assert result == expected

    def test_xyxy_to_cxcywh_single_bbox(self):
        """Test converting single bbox from xyxy to cxcywh format."""
        bbox = [10.0, 20.0, 160.0, 220.0]
        result = convert_bbox_format(bbox, "xyxy", "cxcywh")
        # Center and size: ((10+160)/2, (20+220)/2, 160-10, 220-20) = (85, 120, 150, 200)
        expected = [85.0, 120.0, 150.0, 200.0]
        assert result == expected

    def test_same_format_conversion(self):
        """Test that converting to same format returns unchanged bbox."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        result = convert_bbox_format(bbox, "xywh", "xywh")
        assert result == bbox


class TestConvertBboxFormatBatchProcessing:
    """Test convert_bbox_format() with multiple bboxes."""

    def test_multiple_bboxes_xywh_to_xyxy(self):
        """Test converting multiple bboxes from xywh to xyxy."""
        bboxes = [
            [10.0, 20.0, 150.0, 200.0],
            [100.0, 150.0, 100.0, 100.0]
        ]
        result = convert_bbox_format(bboxes, "xywh", "xyxy")
        expected = [
            [10.0, 20.0, 160.0, 220.0],
            [100.0, 150.0, 200.0, 250.0]
        ]
        assert result == expected

    def test_multiple_bboxes_cxcywh_to_xywh(self):
        """Test converting multiple bboxes from center to top-left format."""
        bboxes = [
            [85.0, 120.0, 150.0, 200.0],
            [150.0, 200.0, 100.0, 100.0]
        ]
        result = convert_bbox_format(bboxes, "cxcywh", "xywh")
        expected = [
            [10.0, 20.0, 150.0, 200.0],
            [100.0, 150.0, 100.0, 100.0]
        ]
        assert result == expected


class TestConvertBboxFormatNormalization:
    """Test convert_bbox_format() with normalization."""

    def test_normalize_xywh_single_bbox(self):
        """Test normalizing single bbox to [0, 1] range."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        result = convert_bbox_format(
            bbox, "xywh", "xywh", 
            image_width=640, image_height=480,
            normalize=True
        )
        expected = [
            10.0 / 640,
            20.0 / 480,
            150.0 / 640,
            200.0 / 480
        ]
        assert result == expected

    def test_denormalize_xywh_single_bbox(self):
        """Test denormalizing single bbox from [0, 1] to pixel range."""
        bbox = [10.0 / 640, 20.0 / 480, 150.0 / 640, 200.0 / 480]
        result = convert_bbox_format(
            bbox, "xywh", "xywh",
            image_width=640, image_height=480,
            denormalize=True
        )
        expected = [10.0, 20.0, 150.0, 200.0]
        # Use approximate comparison for floating point
        assert all(abs(a - b) < 1e-9 for a, b in zip(result, expected))

    def test_normalize_multiple_bboxes(self):
        """Test normalizing multiple bboxes."""
        bboxes = [
            [10.0, 20.0, 150.0, 200.0],
            [100.0, 150.0, 100.0, 100.0]
        ]
        result = convert_bbox_format(
            bboxes, "xywh", "xywh",
            image_width=640, image_height=480,
            normalize=True
        )
        expected = [
            [10.0 / 640, 20.0 / 480, 150.0 / 640, 200.0 / 480],
            [100.0 / 640, 150.0 / 480, 100.0 / 640, 100.0 / 480]
        ]
        assert result == expected

    def test_normalize_and_convert_format(self):
        """Test format conversion combined with normalization."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        result = convert_bbox_format(
            bbox, "xywh", "xyxy",
            image_width=640, image_height=480,
            normalize=True
        )
        # First convert xywh to xyxy: [10, 20, 160, 220]
        # Then normalize: [10/640, 20/480, 160/640, 220/480]
        expected = [
            10.0 / 640,
            20.0 / 480,
            160.0 / 640,
            220.0 / 480
        ]
        assert result == expected

    def test_denormalize_and_convert_format(self):
        """Test denormalization combined with format conversion."""
        bbox = [10.0 / 640, 20.0 / 480, 160.0 / 640, 220.0 / 480]
        result = convert_bbox_format(
            bbox, "xyxy", "xywh",
            image_width=640, image_height=480,
            denormalize=True
        )
        # First denormalize: [10, 20, 160, 220]
        # Then convert xyxy to xywh: [10, 20, 150, 200]
        expected = [10.0, 20.0, 150.0, 200.0]
        assert all(abs(a - b) < 1e-9 for a, b in zip(result, expected))


class TestConvertBboxFormatEdgeCases:
    """Test convert_bbox_format() with edge cases."""

    def test_zero_width_bbox(self):
        """Test that zero-width bbox is handled correctly."""
        bbox = [10.0, 20.0, 0.0, 200.0]
        result = convert_bbox_format(bbox, "xywh", "xyxy")
        expected = [10.0, 20.0, 10.0, 220.0]
        assert result == expected

    def test_zero_height_bbox(self):
        """Test that zero-height bbox is handled correctly."""
        bbox = [10.0, 20.0, 150.0, 0.0]
        result = convert_bbox_format(bbox, "xywh", "xyxy")
        expected = [10.0, 20.0, 160.0, 20.0]
        assert result == expected

    def test_zero_area_bbox(self):
        """Test that zero-area bbox is handled correctly."""
        bbox = [10.0, 20.0, 0.0, 0.0]
        result = convert_bbox_format(bbox, "xywh", "xyxy")
        expected = [10.0, 20.0, 10.0, 20.0]
        assert result == expected

    def test_zero_coordinates(self):
        """Test that zero coordinates are handled correctly."""
        bbox = [0.0, 0.0, 100.0, 100.0]
        result = convert_bbox_format(bbox, "xywh", "xyxy")
        expected = [0.0, 0.0, 100.0, 100.0]
        assert result == expected

    def test_large_coordinates(self):
        """Test that large coordinates are handled correctly."""
        bbox = [5000.0, 3000.0, 2000.0, 1500.0]
        result = convert_bbox_format(bbox, "xywh", "xyxy")
        expected = [5000.0, 3000.0, 7000.0, 4500.0]
        assert result == expected

    def test_fractional_coordinates(self):
        """Test that fractional coordinates are preserved."""
        bbox = [10.5, 20.3, 150.7, 200.9]
        result = convert_bbox_format(bbox, "xywh", "xyxy")
        expected = [10.5, 20.3, 161.2, 221.2]
        # Use approximate comparison for floating point arithmetic
        assert all(abs(a - b) < 1e-9 for a, b in zip(result, expected))


class TestConvertBboxFormatErrorHandling:
    """Test convert_bbox_format() error handling."""

    def test_invalid_source_format(self):
        """Test that invalid source format raises ValueError."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        with pytest.raises(ValueError, match="Invalid source_format"):
            convert_bbox_format(bbox, "invalid", "xywh")

    def test_invalid_target_format(self):
        """Test that invalid target format raises ValueError."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        with pytest.raises(ValueError, match="Invalid target_format"):
            convert_bbox_format(bbox, "xywh", "invalid")

    def test_missing_image_width_normalize(self):
        """Test that missing image_width for normalization raises ValueError."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        with pytest.raises(ValueError, match="image_width and image_height are required"):
            convert_bbox_format(bbox, "xywh", "xywh", image_width=None, image_height=480, normalize=True)

    def test_missing_image_height_normalize(self):
        """Test that missing image_height for normalization raises ValueError."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        with pytest.raises(ValueError, match="image_width and image_height are required"):
            convert_bbox_format(bbox, "xywh", "xywh", image_width=640, image_height=None, normalize=True)

    def test_missing_dimensions_denormalize(self):
        """Test that missing dimensions for denormalization raises ValueError."""
        bbox = [0.1, 0.2, 0.3, 0.4]
        with pytest.raises(ValueError, match="image_width and image_height are required"):
            convert_bbox_format(bbox, "xywh", "xywh", denormalize=True)

    def test_zero_image_width(self):
        """Test that zero image width raises ValueError."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        with pytest.raises(ValueError, match="Invalid image dimensions"):
            convert_bbox_format(bbox, "xywh", "xywh", image_width=0, image_height=480, normalize=True)

    def test_negative_image_height(self):
        """Test that negative image height raises ValueError."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        with pytest.raises(ValueError, match="Invalid image dimensions"):
            convert_bbox_format(bbox, "xywh", "xywh", image_width=640, image_height=-480, normalize=True)

    def test_malformed_bbox_too_few_values(self):
        """Test that bbox with too few values raises ValueError."""
        bbox = [10.0, 20.0, 150.0]
        with pytest.raises(ValueError, match="Each bbox must have exactly 4 values"):
            convert_bbox_format(bbox, "xywh", "xyxy")

    def test_malformed_bbox_too_many_values(self):
        """Test that bbox with too many values raises ValueError."""
        bbox = [10.0, 20.0, 150.0, 200.0, 50.0]
        with pytest.raises(ValueError, match="Each bbox must have exactly 4 values"):
            convert_bbox_format(bbox, "xywh", "xyxy")

    def test_malformed_batch_bbox(self):
        """Test that batch with malformed bbox raises ValueError."""
        bboxes = [
            [10.0, 20.0, 150.0, 200.0],
            [100.0, 150.0, 100.0]  # Too few values
        ]
        with pytest.raises(ValueError, match="Each bbox must have exactly 4 values"):
            convert_bbox_format(bboxes, "xywh", "xyxy")


class TestConvertBboxFormatReturnStructure:
    """Test convert_bbox_format() return structure."""

    def test_single_bbox_returns_single_list(self):
        """Test that single bbox input returns single list (not nested)."""
        bbox = [10.0, 20.0, 150.0, 200.0]
        result = convert_bbox_format(bbox, "xywh", "xyxy")
        assert isinstance(result, list)
        assert len(result) == 4
        assert all(isinstance(x, (int, float)) for x in result)

    def test_batch_bboxes_returns_list_of_lists(self):
        """Test that batch input returns list of lists."""
        bboxes = [
            [10.0, 20.0, 150.0, 200.0],
            [100.0, 150.0, 100.0, 100.0]
        ]
        result = convert_bbox_format(bboxes, "xywh", "xyxy")
        assert isinstance(result, list)
        assert len(result) == 2
        assert all(isinstance(bbox, list) and len(bbox) == 4 for bbox in result)



class TestComputeAnnotationStatistics:
    """Test compute_annotation_statistics() function.
    
    Tests comprehensive annotation statistics computation including
    bounding box area and aspect ratio distributions.
    
    **Validates: Requirements FR6** - Annotation statistics computation
    """

    def test_basic_statistics_single_annotation(self):
        """Test statistics computation with single annotation."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 100.0, 200.0],
                    "area": 20000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        # Verify basic counts
        assert stats["num_images"] == 1
        assert stats["num_annotations"] == 1
        
        # Verify bbox area stats (single value)
        assert stats["bbox_area_stats"]["mean"] == 20000.0
        assert stats["bbox_area_stats"]["std"] == 0.0
        assert stats["bbox_area_stats"]["min"] == 20000.0
        assert stats["bbox_area_stats"]["max"] == 20000.0
        
        # Verify aspect ratio stats (single value: 100/200 = 0.5)
        assert stats["bbox_aspect_ratios"]["mean"] == 0.5
        assert stats["bbox_aspect_ratios"]["std"] == 0.0
        assert stats["bbox_aspect_ratios"]["min"] == 0.5
        assert stats["bbox_aspect_ratios"]["max"] == 0.5

    def test_statistics_multiple_annotations(self):
        """Test statistics computation with multiple annotations."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480},
                {"id": 2, "file_name": "img_2.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 100.0, 150.0],
                    "area": 15000.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [150.0, 50.0, 200.0, 200.0],
                    "area": 40000.0,
                    "iscrowd": 0
                },
                {
                    "id": 3,
                    "image_id": 2,
                    "category_id": 1,
                    "bbox": [5.0, 10.0, 50.0, 100.0],
                    "area": 5000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        # Verify counts
        assert stats["num_images"] == 2
        assert stats["num_annotations"] == 3
        
        # Verify bbox area stats
        # Areas: [15000, 40000, 5000], mean = 20000
        assert stats["bbox_area_stats"]["mean"] == 20000.0
        assert stats["bbox_area_stats"]["min"] == 5000.0
        assert stats["bbox_area_stats"]["max"] == 40000.0
        # Median should be 15000
        assert stats["bbox_area_stats"]["percentile_50"] == 15000.0

    def test_statistics_aspect_ratios(self):
        """Test aspect ratio statistics computation."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                # Aspect ratio: 100/200 = 0.5
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 100.0, 200.0],
                    "area": 20000.0,
                    "iscrowd": 0
                },
                # Aspect ratio: 200/200 = 1.0
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [150.0, 50.0, 200.0, 200.0],
                    "area": 40000.0,
                    "iscrowd": 0
                },
                # Aspect ratio: 50/100 = 0.5
                {
                    "id": 3,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [5.0, 10.0, 50.0, 100.0],
                    "area": 5000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        # Verify aspect ratio stats
        # Ratios: [0.5, 1.0, 0.5], mean = (0.5 + 1.0 + 0.5) / 3 = 2.0 / 3
        assert stats["bbox_aspect_ratios"]["min"] == 0.5
        assert stats["bbox_aspect_ratios"]["max"] == 1.0
        assert abs(stats["bbox_aspect_ratios"]["mean"] - 2.0/3) < 1e-9

    def test_statistics_percentiles(self):
        """Test percentile calculations in statistics."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                # Areas: 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000
                {"id": i, "image_id": 1, "category_id": 1, "bbox": [0, 0, i*10, 100], "area": i*1000, "iscrowd": 0}
                for i in range(1, 11)
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        # For 10 areas: 1000, 2000, ..., 10000
        # numpy.percentile uses linear interpolation by default
        # 25th percentile = 3250, 50th percentile = 5500, 75th percentile = 7750
        assert stats["bbox_area_stats"]["min"] == 1000.0
        assert stats["bbox_area_stats"]["max"] == 10000.0
        assert stats["bbox_area_stats"]["percentile_25"] == 3250.0
        assert stats["bbox_area_stats"]["percentile_50"] == 5500.0
        assert stats["bbox_area_stats"]["percentile_75"] == 7750.0

    def test_statistics_empty_annotations(self):
        """Test statistics with empty annotations array."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        assert stats["num_images"] == 1
        assert stats["num_annotations"] == 0
        
        # Statistics should be NaN
        assert np.isnan(stats["bbox_area_stats"]["mean"])
        assert np.isnan(stats["bbox_area_stats"]["std"])
        assert np.isnan(stats["bbox_aspect_ratios"]["mean"])
        assert np.isnan(stats["bbox_aspect_ratios"]["std"])

    def test_statistics_zero_height_bbox(self):
        """Test statistics handling of zero-height bboxes (division by zero edge case)."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                # Normal bbox: aspect ratio = 100/200 = 0.5
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 100.0, 200.0],
                    "area": 20000.0,
                    "iscrowd": 0
                },
                # Zero-height bbox: should be skipped in aspect ratio calculation
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [150.0, 50.0, 200.0, 0.0],
                    "area": 0.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        # Bbox area stats should include both (mean includes 0)
        assert stats["bbox_area_stats"]["min"] == 0.0
        assert stats["bbox_area_stats"]["max"] == 20000.0
        
        # Aspect ratio should only include non-zero height bbox
        assert stats["bbox_aspect_ratios"]["mean"] == 0.5
        assert stats["bbox_aspect_ratios"]["min"] == 0.5
        assert stats["bbox_aspect_ratios"]["max"] == 0.5

    def test_statistics_dict_structure(self):
        """Test that returned dictionary has correct structure and all keys."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 100.0, 200.0],
                    "area": 20000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        # Verify top-level keys
        assert "num_images" in stats
        assert "num_annotations" in stats
        assert "bbox_area_stats" in stats
        assert "bbox_aspect_ratios" in stats
        
        # Verify bbox_area_stats keys
        area_keys = {"mean", "std", "min", "max", "percentile_25", "percentile_50", "percentile_75"}
        assert set(stats["bbox_area_stats"].keys()) == area_keys
        
        # Verify bbox_aspect_ratios keys
        ratio_keys = {"mean", "std", "min", "max", "percentile_25", "percentile_50", "percentile_75"}
        assert set(stats["bbox_aspect_ratios"].keys()) == ratio_keys

    def test_statistics_large_dataset(self):
        """Test statistics with larger realistic dataset."""
        # Create dataset with 50 images and 150 annotations
        images = [{"id": i, "file_name": f"img_{i}.jpg", "width": 640, "height": 480} for i in range(1, 51)]
        
        annotations = []
        ann_id = 1
        for img_id in range(1, 51):
            # 3 annotations per image
            for j in range(3):
                width = 50 + (img_id * j) % 100
                height = 100 + (img_id * j) % 150
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, float(width), float(height)],
                    "area": float(width * height),
                    "iscrowd": 0
                })
                ann_id += 1
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        assert stats["num_images"] == 50
        assert stats["num_annotations"] == 150
        
        # Verify all statistics are computed
        assert not np.isnan(stats["bbox_area_stats"]["mean"])
        assert not np.isnan(stats["bbox_aspect_ratios"]["mean"])
        assert stats["bbox_area_stats"]["min"] > 0
        assert stats["bbox_area_stats"]["max"] > stats["bbox_area_stats"]["min"]

    def test_statistics_malformed_bbox(self):
        """Test that malformed bboxes raise appropriate errors."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0],  # Only 2 values instead of 4
                    "area": 0.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        with pytest.raises(ValueError, match="malformed bbox"):
            compute_annotation_statistics(data)

    def test_statistics_negative_height_bbox(self):
        """Test that negative height bboxes raise appropriate errors."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 100.0, -200.0],  # Negative height
                    "area": -20000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        with pytest.raises(ValueError, match="negative height"):
            compute_annotation_statistics(data)

    def test_statistics_return_types(self):
        """Test that statistics returns correct types."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 100.0, 200.0],
                    "area": 20000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        # Verify return types
        assert isinstance(stats, dict)
        assert isinstance(stats["num_images"], int)
        assert isinstance(stats["num_annotations"], int)
        assert isinstance(stats["bbox_area_stats"], dict)
        assert isinstance(stats["bbox_aspect_ratios"], dict)
        
        # Verify all values in nested dicts are numeric
        for key, value in stats["bbox_area_stats"].items():
            assert isinstance(value, (int, float, np.floating)) or np.isnan(value)
        for key, value in stats["bbox_aspect_ratios"].items():
            assert isinstance(value, (int, float, np.floating)) or np.isnan(value)

    def test_statistics_no_images(self):
        """Test statistics with dataset containing no images."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        assert stats["num_images"] == 0
        assert stats["num_annotations"] == 0
        assert np.isnan(stats["bbox_area_stats"]["mean"])

    def test_statistics_very_small_bboxes(self):
        """Test statistics with very small bounding boxes."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 20.0, 0.1, 0.1],
                    "area": 0.01,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [150.0, 50.0, 0.5, 0.5],
                    "area": 0.25,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        # Use approximate equality for floating point
        assert abs(stats["bbox_area_stats"]["min"] - 0.01) < 1e-9
        assert abs(stats["bbox_area_stats"]["max"] - 0.25) < 1e-9
        # Both have ratio 0.1/0.1=1.0 and 0.5/0.5=1.0, so mean should be 1.0
        assert abs(stats["bbox_aspect_ratios"]["mean"] - 1.0) < 1e-9

    def test_statistics_very_large_bboxes(self):
        """Test statistics with very large bounding boxes."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [0.0, 0.0, 10000.0, 20000.0],
                    "area": 200000000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        stats = compute_annotation_statistics(data)
        
        assert stats["bbox_area_stats"]["mean"] == 200000000.0
        assert stats["bbox_aspect_ratios"]["mean"] == 0.5
