"""
Unit tests for model.py - testing ConvBlock and RoboticArmDetector.
"""

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from src.model import ConvBlock, RoboticArmDetector, load_checkpoint, save_checkpoint


class TestConvBlock:
    """Test suite for ConvBlock module."""

    def test_convblock_creation(self):
        """Test that ConvBlock can be instantiated with basic parameters."""
        block = ConvBlock(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
        assert isinstance(block, nn.Module)
        assert isinstance(block.conv, nn.Conv2d)
        assert isinstance(block.bn, nn.BatchNorm2d)
        assert isinstance(block.relu, nn.ReLU)

    def test_convblock_relu_inplace(self):
        """Test that ReLU is configured with inplace=True for efficiency."""
        block = ConvBlock(3, 64, kernel_size=3, stride=1, padding=1)
        assert block.relu.inplace is True

    def test_convblock_forward_pass(self):
        """Test forward pass through ConvBlock."""
        block = ConvBlock(3, 64, kernel_size=7, stride=2, padding=3)
        x = torch.randn(2, 3, 224, 224)
        output = block(x)
        
        # For kernel_size=7, stride=2, padding=3 on 224x224:
        # output_size = floor((224 - 7 + 2*3) / 2) + 1 = 112
        assert output.shape == (2, 64, 112, 112)

    def test_convblock_output_channels(self):
        """Test that output has correct number of channels."""
        in_channels = 3
        out_channels = 128
        block = ConvBlock(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        
        x = torch.randn(1, in_channels, 64, 64)
        output = block(x)
        
        assert output.shape[1] == out_channels

    def test_convblock_relu_activation(self):
        """Test that ReLU activation produces non-negative outputs."""
        block = ConvBlock(3, 64, kernel_size=3, stride=1, padding=1)
        x = torch.randn(4, 3, 32, 32)
        output = block(x)
        
        # ReLU should produce non-negative values
        assert (output >= 0).all()

    def test_convblock_different_kernels(self):
        """Test ConvBlock with different kernel sizes, strides, and padding."""
        configs = [
            {'kernel_size': 3, 'stride': 1, 'padding': 1},
            {'kernel_size': 5, 'stride': 2, 'padding': 2},
            {'kernel_size': 7, 'stride': 1, 'padding': 3},
        ]
        
        for config in configs:
            block = ConvBlock(3, 64, **config)
            x = torch.randn(1, 3, 64, 64)
            output = block(x)
            assert output.shape[0] == 1
            assert output.shape[1] == 64

    def test_convblock_train_eval_modes(self):
        """Test that ConvBlock works in both train and eval modes."""
        block = ConvBlock(3, 64, kernel_size=3, stride=1, padding=1)
        x = torch.randn(1, 3, 32, 32)
        
        # Test train mode
        block.train()
        output_train = block(x)
        assert output_train.shape == (1, 64, 32, 32)
        
        # Test eval mode
        block.eval()
        output_eval = block(x)
        assert output_eval.shape == (1, 64, 32, 32)

    def test_convblock_batch_norm_effects(self):
        """Test that batch norm layers affect training vs eval modes."""
        block = ConvBlock(3, 64, kernel_size=3, stride=1, padding=1)
        x = torch.randn(4, 3, 32, 32)
        
        # In train mode, batch norm uses batch statistics
        block.train()
        output_train1 = block(x)
        output_train2 = block(x)
        # Outputs may differ due to batch norm statistics
        
        # In eval mode, batch norm uses running statistics
        block.eval()
        output_eval1 = block(x)
        output_eval2 = block(x)
        # Outputs should be identical
        torch.testing.assert_close(output_eval1, output_eval2)

    def test_convblock_kwargs_flexibility(self):
        """Test that ConvBlock accepts **kwargs for Conv2d parameters."""
        # Test with explicit parameters
        block = ConvBlock(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1,
            dilation=1,
            groups=1,
        )
        x = torch.randn(1, 64, 32, 32)
        output = block(x)
        assert output.shape == (1, 128, 32, 32)


class TestRoboticArmDetector:
    """Test suite for RoboticArmDetector model."""

    def test_detector_creation(self):
        """Test that RoboticArmDetector can be instantiated."""
        model = RoboticArmDetector(num_anchors=5, input_channels=3, num_classes=1)
        assert isinstance(model, nn.Module)

    def test_detector_forward_pass(self):
        """Test forward pass through RoboticArmDetector."""
        model = RoboticArmDetector(num_anchors=5, input_channels=3, num_classes=1)
        x = torch.randn(2, 3, 640, 640)
        bbox_preds, class_scores = model(x)
        
        # For 640x640 input with 5x5 patches (16x downsampling):
        # Feature map: 40x40, num_predictions: 5*40*40 = 8000
        assert bbox_preds.shape[0] == 2  # batch size
        assert bbox_preds.shape[2] == 4  # 4 bbox coords (cx, cy, w, h)
        assert class_scores.shape[0] == 2  # batch size
        assert class_scores.shape[2] == 1  # num_classes

    def test_detector_bbox_normalization(self):
        """Test that model outputs normalized bboxes in [0, 1] range."""
        model = RoboticArmDetector(num_anchors=5, input_channels=3, num_classes=1)
        x = torch.randn(4, 3, 320, 320)
        bbox_preds, _ = model(x)
        
        # Sigmoid ensures values in [0, 1]
        assert bbox_preds.min() >= 0.0
        assert bbox_preds.max() <= 1.0

    def test_detector_different_input_sizes(self):
        """Test detector with various input sizes."""
        model = RoboticArmDetector()
        input_sizes = [(512, 512), (448, 448), (320, 320), (640, 640)]
        
        for h, w in input_sizes:
            x = torch.randn(1, 3, h, w)
            bbox_preds, class_scores = model(x)
            assert bbox_preds.shape[0] == 1
            assert bbox_preds.shape[2] == 4
            assert class_scores.shape[2] == 1

    def test_detector_train_eval_modes(self):
        """Test that detector works in both train and eval modes."""
        model = RoboticArmDetector()
        x = torch.randn(1, 3, 320, 320)
        
        # Train mode
        model.train()
        bbox_train, cls_train = model(x)
        assert bbox_train.shape[2] == 4
        
        # Eval mode
        model.eval()
        bbox_eval, cls_eval = model(x)
        assert bbox_eval.shape[2] == 4

    def test_detector_no_nan_inf(self):
        """Test that model outputs don't contain NaN or Inf values."""
        model = RoboticArmDetector()
        x = torch.randn(2, 3, 256, 256)
        bbox_preds, class_scores = model(x)
        
        assert not torch.isnan(bbox_preds).any()
        assert not torch.isinf(bbox_preds).any()
        assert not torch.isnan(class_scores).any()
        assert not torch.isinf(class_scores).any()

    def test_detector_configurable_anchors_classes(self):
        """Test detector with different num_anchors and num_classes."""
        configs = [
            {'num_anchors': 1, 'num_classes': 1},
            {'num_anchors': 5, 'num_classes': 1},
            {'num_anchors': 9, 'num_classes': 2},
        ]
        
        for config in configs:
            model = RoboticArmDetector(**config)
            x = torch.randn(1, 3, 256, 256)
            bbox_preds, class_scores = model(x)
            
            assert bbox_preds.shape[2] == 4
            assert class_scores.shape[2] == config['num_classes']


class TestCheckpointManagement:
    """Test suite for checkpoint save/load functionality."""

    def test_save_checkpoint(self):
        """Test that checkpoint can be saved to disk."""
        model = RoboticArmDetector()
        optimizer = torch.optim.Adam(model.parameters())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "checkpoint.pth"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=5,
                loss=0.123,
                path=checkpoint_path,
            )
            
            assert checkpoint_path.exists()

    def test_load_checkpoint(self):
        """Test that checkpoint can be loaded from disk."""
        model = RoboticArmDetector()
        optimizer = torch.optim.Adam(model.parameters())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "checkpoint.pth"
            
            # Save
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=10,
                loss=0.5,
                path=checkpoint_path,
            )
            
            # Load
            new_model = RoboticArmDetector()
            new_optimizer = torch.optim.Adam(new_model.parameters())
            epoch = load_checkpoint(checkpoint_path, new_model, new_optimizer)
            
            assert epoch == 10

    def test_checkpoint_round_trip(self):
        """Test that model parameters match after save/load cycle."""
        model1 = RoboticArmDetector()
        optimizer = torch.optim.Adam(model1.parameters())
        
        # Get original state
        original_state = {k: v.clone() for k, v in model1.state_dict().items()}
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "checkpoint.pth"
            
            # Save
            save_checkpoint(model1, optimizer, epoch=5, loss=0.1, path=checkpoint_path)
            
            # Load into new model
            model2 = RoboticArmDetector()
            load_checkpoint(checkpoint_path, model2)
            
            # Compare states
            loaded_state = model2.state_dict()
            for key in original_state:
                torch.testing.assert_close(original_state[key], loaded_state[key])

    def test_checkpoint_creates_parent_dirs(self):
        """Test that save_checkpoint creates parent directories if needed."""
        model = RoboticArmDetector()
        optimizer = torch.optim.Adam(model.parameters())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "nested" / "dirs" / "checkpoint.pth"
            save_checkpoint(model, optimizer, epoch=1, loss=0.1, path=checkpoint_path)
            
            assert checkpoint_path.exists()
            assert checkpoint_path.parent.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
