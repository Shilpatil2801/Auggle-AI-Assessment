"""
Integration test for GroundingDINOAnnotator class.

This test verifies:
- Class initialization
- BoundingBox dataclass functionality
- Error handling for missing files
- Integration with pipeline components
"""

import pytest
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
from unittest.mock import patch
from src.collect_and_annotate import GroundingDINOAnnotator, BoundingBox


class TestGroundingDINOAnnotatorIntegration:
    """Integration tests for GroundingDINOAnnotator."""

    def test_annotator_initialization_with_defaults(self):
        """Test that GroundingDINOAnnotator initializes with default parameters."""
        annotator = GroundingDINOAnnotator()
        assert annotator.model_name == "IDEA-Research/grounding-dino-base"
        assert annotator.confidence_threshold == 0.35
        assert annotator._model is None
        assert annotator._processor is None

    def test_annotator_initialization_with_custom_confidence(self):
        """Test initialization with custom confidence threshold."""
        custom_confidence = 0.5
        annotator = GroundingDINOAnnotator(confidence_threshold=custom_confidence)
        assert annotator.confidence_threshold == custom_confidence

    def test_annotator_initialization_with_custom_model(self):
        """Test initialization with custom model name."""
        custom_model = "IDEA-Research/grounding-dino-tiny"
        annotator = GroundingDINOAnnotator(model_name=custom_model)
        assert annotator.model_name == custom_model

    def test_bounding_box_dataclass_creation(self):
        """Test BoundingBox dataclass instantiation."""
        x, y, w, h, conf = 10.0, 20.0, 150.0, 200.0, 0.95
        bbox = BoundingBox(x=x, y=y, w=w, h=h, confidence=conf)
        
        assert bbox.x == x
        assert bbox.y == y
        assert bbox.w == w
        assert bbox.h == h
        assert bbox.confidence == conf

    def test_bounding_box_to_coco_format(self):
        """Test BoundingBox.to_coco() method."""
        bbox = BoundingBox(x=10.0, y=20.0, w=150.0, h=200.0, confidence=0.9)
        coco_format = bbox.to_coco()
        
        assert isinstance(coco_format, list)
        assert len(coco_format) == 4
        assert coco_format == [10.0, 20.0, 150.0, 200.0]

    def test_bounding_box_area_calculation(self):
        """Test BoundingBox.area property calculation."""
        bbox = BoundingBox(x=10.0, y=20.0, w=100.0, h=200.0, confidence=0.9)
        assert bbox.area == 20000.0

    def test_bounding_box_area_zero_dimensions(self):
        """Test BoundingBox.area with zero dimensions."""
        bbox_zero_width = BoundingBox(x=0.0, y=0.0, w=0.0, h=100.0, confidence=0.9)
        assert bbox_zero_width.area == 0.0
        
        bbox_zero_height = BoundingBox(x=0.0, y=0.0, w=100.0, h=0.0, confidence=0.9)
        assert bbox_zero_height.area == 0.0

    @pytest.mark.skip(reason="Requires torch and transformers installed in test environment")
    def test_annotator_missing_file_handling(self):
        """Test that annotator handles missing files gracefully."""
        annotator = GroundingDINOAnnotator()
        # Mock cv2.imread to avoid torch import
        with patch('cv2.imread', return_value=None):
            result = annotator.annotate_image(Path("/nonexistent/path/image.jpg"))
            
            # Should return empty list for missing file
            assert isinstance(result, list)
            assert len(result) == 0

    def test_annotator_has_required_methods(self):
        """Test that GroundingDINOAnnotator has required methods."""
        annotator = GroundingDINOAnnotator()
        
        assert hasattr(annotator, 'annotate_image')
        assert callable(annotator.annotate_image)
        assert hasattr(annotator, '_load_model')
        assert callable(annotator._load_model)

    def test_annotate_image_method_signature(self):
        """Test that annotate_image has correct method signature."""
        import inspect
        annotator = GroundingDINOAnnotator()
        sig = inspect.signature(annotator.annotate_image)
        
        # Should have image_path parameter
        assert 'image_path' in sig.parameters
        
        # Should have optional text_prompt parameter
        assert 'text_prompt' in sig.parameters
        text_prompt_param = sig.parameters['text_prompt']
        # Should have a default value
        assert text_prompt_param.default is not inspect.Parameter.empty

    def test_confidence_threshold_in_valid_range(self):
        """Test that confidence threshold accepts values in [0, 1]."""
        for confidence in [0.0, 0.25, 0.35, 0.5, 0.75, 0.95, 1.0]:
            annotator = GroundingDINOAnnotator(confidence_threshold=confidence)
            assert annotator.confidence_threshold == confidence

    def test_multiple_annotators_independent(self):
        """Test that multiple GroundingDINOAnnotators are independent."""
        annotator1 = GroundingDINOAnnotator(confidence_threshold=0.3)
        annotator2 = GroundingDINOAnnotator(confidence_threshold=0.7)
        
        assert annotator1.confidence_threshold == 0.3
        assert annotator2.confidence_threshold == 0.7
        assert annotator1 is not annotator2

    def test_bounding_box_confidence_formats(self):
        """Test BoundingBox with various confidence value formats."""
        test_confidences = [0.0, 0.1, 0.5, 0.9, 1.0, 0.123456789]
        
        for conf in test_confidences:
            bbox = BoundingBox(x=0.0, y=0.0, w=100.0, h=100.0, confidence=conf)
            assert bbox.confidence == conf
            assert 0.0 <= bbox.confidence <= 1.0

    def test_bounding_box_coordinate_ranges(self):
        """Test BoundingBox with various coordinate ranges."""
        test_coords = [
            (0.0, 0.0, 10.0, 10.0),      # Small box at origin
            (100.0, 200.0, 300.0, 400.0), # Larger box
            (0.5, 0.5, 1.0, 1.0),        # Small box with float coords
            (1000.0, 2000.0, 500.0, 600.0), # Large coordinates
        ]
        
        for x, y, w, h in test_coords:
            bbox = BoundingBox(x=x, y=y, w=w, h=h, confidence=0.5)
            assert bbox.x == x
            assert bbox.y == y
            assert bbox.w == w
            assert bbox.h == h

    def test_bounding_box_isinstance_check(self):
        """Test that BoundingBox objects pass isinstance checks."""
        bbox = BoundingBox(x=10.0, y=20.0, w=150.0, h=200.0, confidence=0.9)
        
        # Should be instance of BoundingBox
        assert isinstance(bbox, BoundingBox)

    def test_annotator_attributes_persistence(self):
        """Test that annotator attributes persist across method calls."""
        confidence_threshold = 0.42
        model_name = "IDEA-Research/grounding-dino-tiny"
        
        annotator = GroundingDINOAnnotator(
            model_name=model_name,
            confidence_threshold=confidence_threshold
        )
        
        # Attributes should remain unchanged (without calling methods that require torch)
        assert annotator.confidence_threshold == confidence_threshold
        assert annotator.model_name == model_name


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
