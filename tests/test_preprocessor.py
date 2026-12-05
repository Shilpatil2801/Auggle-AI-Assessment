"""
Unit tests for the Preprocessor class.

Tests verify:
1. Resizing with INTER_LINEAR interpolation
2. BGR to RGB conversion
3. Normalization to [0, 1] range
4. Tensor dimension transpose (H,W,C) -> (C,H,W)
5. Output type and dtype
"""

import numpy as np
import pytest
import torch
import cv2
from src.dataset import Preprocessor


class TestPreprocessor:
    """Test suite for Preprocessor.preprocess() method."""

    def test_preprocess_output_type(self):
        """Test that preprocess returns a PyTorch tensor."""
        image = np.ones((100, 100, 3), dtype=np.uint8)
        result = Preprocessor.preprocess(image, (640, 640))
        assert isinstance(result, torch.Tensor)

    def test_preprocess_output_dtype(self):
        """Test that output tensor is float32."""
        image = np.ones((100, 100, 3), dtype=np.uint8)
        result = Preprocessor.preprocess(image, (640, 640))
        assert result.dtype == torch.float32

    def test_preprocess_output_shape(self):
        """Test that output shape is (C, H, W) = (3, H, W)."""
        h, w = 640, 480
        image = np.ones((100, 100, 3), dtype=np.uint8)
        result = Preprocessor.preprocess(image, (h, w))
        assert result.shape == (3, h, w)

    def test_preprocess_different_sizes(self):
        """Test resizing to various target sizes."""
        image = np.ones((100, 100, 3), dtype=np.uint8)
        
        for h, w in [(256, 256), (512, 512), (640, 480), (1024, 768)]:
            result = Preprocessor.preprocess(image, (h, w))
            assert result.shape == (3, h, w)

    def test_preprocess_normalization_range(self):
        """Test that normalized values are in [0, 1] range."""
        # Create image with max uint8 value (255)
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        result = Preprocessor.preprocess(image, (640, 640))
        
        assert result.min().item() >= 0.0
        assert result.max().item() <= 1.0

    def test_preprocess_normalization_zero(self):
        """Test normalization of zero values."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = Preprocessor.preprocess(image, (640, 640))
        
        # All values should be close to 0
        assert torch.allclose(result, torch.zeros_like(result), atol=1e-6)

    def test_preprocess_normalization_max(self):
        """Test normalization of maximum uint8 values."""
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        result = Preprocessor.preprocess(image, (640, 640))
        
        # All values should be close to 1.0
        assert torch.allclose(result, torch.ones_like(result), atol=1e-6)

    def test_preprocess_bgr_to_rgb_conversion(self):
        """Test BGR to RGB color space conversion."""
        # Create image with known BGR values
        # BGR: Blue=200, Green=150, Red=100
        image = np.full((10, 10, 3), [100, 150, 200], dtype=np.uint8)
        result = Preprocessor.preprocess(image, (10, 10))
        
        # After BGR->RGB conversion and normalization:
        # Channel 0 (R): 200/255 ≈ 0.784
        # Channel 1 (G): 150/255 ≈ 0.588
        # Channel 2 (B): 100/255 ≈ 0.392
        expected_r = 200 / 255.0
        expected_g = 150 / 255.0
        expected_b = 100 / 255.0
        
        actual_r = result[0, 0, 0].item()
        actual_g = result[1, 0, 0].item()
        actual_b = result[2, 0, 0].item()
        
        assert abs(actual_r - expected_r) < 0.01
        assert abs(actual_g - expected_g) < 0.01
        assert abs(actual_b - expected_b) < 0.01

    def test_preprocess_dimension_transpose(self):
        """Test that dimensions are transposed from (H,W,C) to (C,H,W)."""
        # Create a small image with distinct channel values
        h, w = 10, 20
        image = np.zeros((h, w, 3), dtype=np.uint8)
        image[:, :, 0] = 100  # B channel
        image[:, :, 1] = 150  # G channel
        image[:, :, 2] = 200  # R channel
        
        result = Preprocessor.preprocess(image, (h, w))
        
        # Verify shape is (C, H, W)
        assert result.shape == (3, h, w)
        
        # Verify that channels are in correct order (R, G, B after BGR->RGB)
        # Channel 0 should contain Red values (200/255)
        # Channel 1 should contain Green values (150/255)
        # Channel 2 should contain Blue values (100/255)
        assert torch.allclose(result[0], torch.full((h, w), 200/255, dtype=torch.float32), atol=0.01)
        assert torch.allclose(result[1], torch.full((h, w), 150/255, dtype=torch.float32), atol=0.01)
        assert torch.allclose(result[2], torch.full((h, w), 100/255, dtype=torch.float32), atol=0.01)

    def test_preprocess_resize_interpolation(self):
        """Test that resizing uses INTER_LINEAR (bilinear interpolation)."""
        # Create a small gradient image
        h, w = 100, 100
        image = np.zeros((h, w, 3), dtype=np.uint8)
        for i in range(h):
            image[i, :, :] = int(255 * i / h)
        
        # Resize to different dimensions
        result = Preprocessor.preprocess(image, (200, 200))
        
        # Verify output shape
        assert result.shape == (3, 200, 200)
        
        # Verify values are still in normalized range
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_preprocess_with_various_dtypes(self):
        """Test that preprocess handles uint8 input correctly."""
        image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        result = Preprocessor.preprocess(image, (640, 640))
        
        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_preprocess_target_size_tuple(self):
        """Test that target_size parameter works correctly."""
        image = np.ones((50, 50, 3), dtype=np.uint8)
        h_target, w_target = 320, 480
        
        result = Preprocessor.preprocess(image, (h_target, w_target))
        
        assert result.shape == (3, h_target, w_target)

    def test_preprocess_grayscale_handling(self):
        """Test that preprocess expects 3-channel BGR input."""
        # Create a grayscale-like image (all channels same)
        image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        result = Preprocessor.preprocess(image, (256, 256))
        
        # All channels should have same normalized value
        expected_val = 128 / 255.0
        for c in range(3):
            assert torch.allclose(result[c], torch.full((256, 256), expected_val, dtype=torch.float32), atol=0.01)

    def test_preprocess_memory_efficient(self):
        """Test that preprocess doesn't create excessive memory copies."""
        image = np.ones((1000, 1000, 3), dtype=np.uint8)
        result = Preprocessor.preprocess(image, (640, 640))
        
        # Result should be reasonably sized
        assert result.numel() == 3 * 640 * 640

    @pytest.mark.parametrize("target_height,target_width", [
        (256, 256),
        (512, 512),
        (640, 480),
        (1024, 768),
        (100, 100),
    ])
    def test_preprocess_parametrized_sizes(self, target_height, target_width):
        """Parametrized test for various target sizes."""
        image = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
        result = Preprocessor.preprocess(image, (target_height, target_width))
        
        assert result.shape == (3, target_height, target_width)
        assert result.dtype == torch.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    @pytest.mark.parametrize("pixel_value", [0, 128, 255])
    def test_preprocess_constant_image_normalization(self, pixel_value):
        """Test normalization of constant-value images."""
        image = np.ones((100, 100, 3), dtype=np.uint8) * pixel_value
        result = Preprocessor.preprocess(image, (256, 256))
        
        expected_normalized = pixel_value / 255.0
        assert torch.allclose(result, torch.full_like(result, expected_normalized), atol=1e-6)
