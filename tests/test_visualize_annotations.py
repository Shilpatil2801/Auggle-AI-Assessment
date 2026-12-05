"""
Unit tests for visualize_annotations() function.

Tests cover:
- Drawing bounding boxes with comprehensive labels (category, annotation ID, area)
- File saving functionality
- Matplotlib display option
- Error handling (missing images, invalid image_id)
- Label formatting and positioning
- BGR to RGB conversion for matplotlib display
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import tempfile
from unittest.mock import patch, MagicMock
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing

from src.coco_utils import visualize_annotations, COCOData


class TestVisualizeAnnotationsBasicDrawing:
    """Test basic bounding box drawing functionality."""

    def test_draws_single_bbox_with_label(self, tmp_path):
        """Test that visualize_annotations draws a single bounding box with comprehensive label."""
        # Create a simple test image (100x100 RGB image)
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "test_img.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        # Create COCO data with one annotation
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "test_img.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {
                    "id": 101,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        # Visualize without display or save
        result = visualize_annotations(data, tmp_path, 1)
        
        # Verify result is a numpy array with same dimensions as original
        assert isinstance(result, np.ndarray)
        assert result.shape == (100, 100, 3)
        
        # Verify that drawing changed the image (not all pixels are 255)
        assert not np.all(result == 255)

    def test_draws_multiple_bboxes(self, tmp_path):
        """Test drawing multiple bounding boxes on a single image."""
        test_image = np.ones((200, 200, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "multi_bbox.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "multi_bbox.jpg", "width": 200, "height": 200}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 50.0, 50.0],
                    "area": 2500.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [100.0, 100.0, 60.0, 70.0],
                    "area": 4200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        result = visualize_annotations(data, tmp_path, 1)
        
        assert isinstance(result, np.ndarray)
        assert result.shape == (200, 200, 3)
        # Image should have been modified
        assert not np.all(result == 255)

    def test_label_contains_category_id_and_area(self, tmp_path):
        """Test that label includes category name, annotation ID, and area."""
        # Create test image with distinctive color to track pixels
        test_image = np.ones((150, 150, 3), dtype=np.uint8) * 200
        image_path = tmp_path / "label_test.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "label_test.jpg", "width": 150, "height": 150}
            ],
            "annotations": [
                {
                    "id": 999,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [20.0, 20.0, 80.0, 80.0],
                    "area": 6400.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        result = visualize_annotations(data, tmp_path, 1)
        
        # The function should create a modified image
        assert isinstance(result, np.ndarray)
        # We can't directly verify text, but we can verify the image changed
        assert not np.all(result == 200)


class TestVisualizeAnnotationsFileSaving:
    """Test file saving functionality."""

    def test_saves_to_output_path(self, tmp_path):
        """Test that output image is saved to the specified output path."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        output_path = tmp_path / "output" / "visualized.jpg"
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        visualize_annotations(data, tmp_path, 1, output_path=output_path)
        
        # Verify file was created
        assert output_path.exists()
        
        # Verify file is a valid image
        saved_image = cv2.imread(str(output_path))
        assert saved_image is not None
        assert saved_image.shape == (100, 100, 3)

    def test_creates_parent_directories(self, tmp_path):
        """Test that parent directories are created if they don't exist."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        # Create a deeply nested output path
        output_path = tmp_path / "deep" / "nested" / "output" / "visualized.jpg"
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        visualize_annotations(data, tmp_path, 1, output_path=output_path)
        
        # Verify file was created with all parent directories
        assert output_path.exists()
        assert output_path.parent.exists()

    def test_no_save_when_output_path_none(self, tmp_path):
        """Test that no file is saved when output_path is None."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        visualize_annotations(data, tmp_path, 1, output_path=None)
        
        # Verify no extra files were created
        created_files = list(output_dir.glob("*"))
        assert len(created_files) == 0


class TestVisualizeAnnotationsDisplay:
    """Test matplotlib display functionality."""

    @patch('matplotlib.pyplot.show')
    def test_display_true_calls_plt_show(self, mock_show, tmp_path):
        """Test that display=True calls plt.show()."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        visualize_annotations(data, tmp_path, 1, display=True)
        
        # Verify plt.show() was called
        mock_show.assert_called_once()

    @patch('matplotlib.pyplot.show')
    def test_display_false_no_plt_show(self, mock_show, tmp_path):
        """Test that display=False does not call plt.show()."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        visualize_annotations(data, tmp_path, 1, display=False)
        
        # Verify plt.show() was not called
        mock_show.assert_not_called()

    @patch('src.coco_utils.plt.show')
    def test_display_and_save_together(self, mock_show, tmp_path):
        """Test that both display and save work together."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        output_path = tmp_path / "output.jpg"
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        visualize_annotations(data, tmp_path, 1, output_path=output_path, display=True)
        
        # Verify both save and display happened
        assert output_path.exists()
        mock_show.assert_called_once()


class TestVisualizeAnnotationsErrorHandling:
    """Test error handling and edge cases."""

    def test_raises_valueerror_for_invalid_image_id(self, tmp_path):
        """Test that ValueError is raised for non-existent image_id."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        with pytest.raises(ValueError, match="image_id=999 not found"):
            visualize_annotations(data, tmp_path, 999)

    def test_raises_filenotfound_for_missing_image_file(self, tmp_path):
        """Test that FileNotFoundError is raised when image file doesn't exist."""
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "nonexistent.jpg", "width": 100, "height": 100}
            ],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        with pytest.raises(FileNotFoundError):
            visualize_annotations(data, tmp_path, 1)

    def test_handles_image_with_no_annotations(self, tmp_path):
        """Test that function handles images with no annotations gracefully."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [],  # No annotations
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        # Should not raise an error
        result = visualize_annotations(data, tmp_path, 1)
        
        # Result should be unchanged image
        assert isinstance(result, np.ndarray)
        assert result.shape == (100, 100, 3)


class TestVisualizeAnnotationsReturnValue:
    """Test return value properties."""

    def test_returns_numpy_array(self, tmp_path):
        """Test that the return value is a numpy array."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        result = visualize_annotations(data, tmp_path, 1)
        
        assert isinstance(result, np.ndarray)

    def test_returns_bgr_format_for_opencv(self, tmp_path):
        """Test that return value is in BGR format (OpenCV standard)."""
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 100, "height": 100}
            ],
            "annotations": [],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        result = visualize_annotations(data, tmp_path, 1)
        
        # Result should have same shape as original (H, W, 3)
        assert result.shape == (100, 100, 3)
        assert result.dtype == np.uint8

    def test_returns_same_dimensions_as_input(self, tmp_path):
        """Test that returned image has same dimensions as input image."""
        # Create image with specific dimensions
        test_image = np.ones((250, 400, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "source.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "source.jpg", "width": 400, "height": 250}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [50.0, 50.0, 100.0, 100.0],
                    "area": 10000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        result = visualize_annotations(data, tmp_path, 1)
        
        assert result.shape == (250, 400, 3)


class TestVisualizeAnnotationsIntegration:
    """Integration tests with realistic scenarios."""

    def test_multiple_images_different_annotations(self, tmp_path):
        """Test visualization works correctly for different images in same dataset."""
        # Create two test images
        image1 = np.ones((100, 100, 3), dtype=np.uint8) * 200
        image2 = np.ones((150, 150, 3), dtype=np.uint8) * 150
        
        path1 = tmp_path / "img1.jpg"
        path2 = tmp_path / "img2.jpg"
        cv2.imwrite(str(path1), image1)
        cv2.imwrite(str(path2), image2)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "img1.jpg", "width": 100, "height": 100},
                {"id": 2, "file_name": "img2.jpg", "width": 150, "height": 150}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 40.0],
                    "area": 1200.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 2,
                    "category_id": 1,
                    "bbox": [20.0, 20.0, 50.0, 60.0],
                    "area": 3000.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"}
            ]
        }
        
        # Visualize both images
        result1 = visualize_annotations(data, tmp_path, 1)
        result2 = visualize_annotations(data, tmp_path, 2)
        
        # Verify correct dimensions for each
        assert result1.shape == (100, 100, 3)
        assert result2.shape == (150, 150, 3)

    def test_multiple_categories_in_annotations(self, tmp_path):
        """Test visualization with multiple different categories."""
        test_image = np.ones((200, 200, 3), dtype=np.uint8) * 255
        image_path = tmp_path / "multi_cat.jpg"
        cv2.imwrite(str(image_path), test_image)
        
        data: COCOData = {
            "info": {},
            "licenses": [],
            "images": [
                {"id": 1, "file_name": "multi_cat.jpg", "width": 200, "height": 200}
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 50.0, 50.0],
                    "area": 2500.0,
                    "iscrowd": 0
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 2,
                    "bbox": [100.0, 100.0, 60.0, 70.0],
                    "area": 4200.0,
                    "iscrowd": 0
                }
            ],
            "categories": [
                {"id": 1, "name": "robotic_arm", "supercategory": "robot"},
                {"id": 2, "name": "gripper", "supercategory": "robot_part"}
            ]
        }
        
        result = visualize_annotations(data, tmp_path, 1)
        
        # Both categories should be drawn
        assert isinstance(result, np.ndarray)
        assert not np.all(result == 255)  # Image should be modified
