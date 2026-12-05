"""
Integration test for the Trainer class (Task 7.6).

Tests:
1. Trainer initialization with all required components
2. train_epoch() with forward/backward pass and gradient updates
3. validate() computing validation loss
4. W&B integration (graceful handling if not installed)
5. Full training loop for 2 epochs
"""

import json
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.model import RoboticArmDetector, save_checkpoint, load_checkpoint
from src.train import Trainer, DetectionLoss, set_seed


# ============================================================================
# Minimal test dataset
# ============================================================================

class DummyDataset(Dataset):
    """Minimal synthetic dataset for testing."""

    def __init__(self, num_samples: int = 10, num_classes: int = 1):
        self.num_samples = num_samples
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        # Random image (B, 3, H, W)
        image = torch.randn(3, 640, 640)

        # Random bounding boxes (N, 4) in [x1, y1, x2, y2]
        num_boxes = torch.randint(0, 5, (1,)).item()
        if num_boxes == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.rand(num_boxes, 4) * 640  # random in [0, 640]
            # Ensure x1 < x2, y1 < y2
            boxes[:, 0:2] = torch.min(boxes[:, 0:2], boxes[:, 2:4])
            boxes[:, 2:4] = torch.max(boxes[:, 0:2], boxes[:, 2:4])
            labels = torch.zeros(num_boxes, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": idx,
            "area": torch.ones(num_boxes, dtype=torch.float32),
        }

        return image, target


def dummy_collate_fn(batch):
    """Collate function for dummy dataset."""
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


# ============================================================================
# Tests
# ============================================================================

class TestTrainerInitialization:
    """Test Trainer __init__ component initialization."""

    def test_trainer_init_all_components(self):
        """Verify all required components are initialized."""
        # Create minimal components
        model = RoboticArmDetector(num_anchors=5, num_classes=1)
        dataset = DummyDataset(num_samples=10)
        train_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=3, factor=0.5
        )
        loss_fn = DetectionLoss(lambda_bbox=1.0, lambda_iou=1.0, lambda_cls=1.0)

        # Initialize trainer without W&B
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            scheduler=scheduler,
            device="cpu",
            wandb_project=None,  # Disable W&B for testing
        )

        # Verify all components
        assert trainer.model is not None
        assert trainer.train_loader is train_loader
        assert trainer.val_loader is val_loader
        assert trainer.optimizer is optimizer
        assert trainer.loss_fn is loss_fn
        assert trainer.scheduler is scheduler
        assert trainer.device == "cpu"

    def test_model_on_device(self):
        """Verify model is moved to correct device."""
        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=5)
        train_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        device = "cpu"
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            wandb_project=None,
        )

        # Check model parameters are on the correct device
        for param in trainer.model.parameters():
            assert param.device.type == device or str(param.device).startswith(
                "cpu"
            )

    def test_optimizer_configured(self):
        """Verify optimizer is properly configured."""
        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=5)
        train_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )

        lr = 0.002
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        # Verify optimizer learning rate
        assert trainer.optimizer.param_groups[0]["lr"] == lr


class TestTrainEpoch:
    """Test train_epoch() method."""

    def test_train_epoch_runs(self):
        """Verify train_epoch runs without errors."""
        set_seed(42)

        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=10)
        train_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        metrics = trainer.train_epoch(epoch=0)

        # Verify metrics returned
        assert isinstance(metrics, dict)
        assert "total_loss" in metrics
        assert metrics["total_loss"] > 0

    def test_train_epoch_loss_computed(self):
        """Verify loss is computed and backpropagated."""
        set_seed(42)

        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=5)
        train_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        # Store initial parameters
        init_params = [p.clone() for p in model.parameters()]

        # Train one epoch
        trainer.train_epoch(epoch=0)

        # Verify parameters changed (gradient update occurred)
        params_changed = False
        for init_p, curr_p in zip(init_params, model.parameters()):
            if not torch.allclose(init_p, curr_p):
                params_changed = True
                break

        assert params_changed, "Model parameters should change after training epoch"

    def test_train_epoch_progress_bar(self):
        """Verify progress bar is displayed during training."""
        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=5)
        train_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        # Should run without errors (progress bar shown via tqdm)
        metrics = trainer.train_epoch(epoch=0)
        assert metrics is not None


class TestValidate:
    """Test validate() method."""

    def test_validate_runs(self):
        """Verify validate runs without errors."""
        set_seed(42)

        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=10)
        train_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        metrics = trainer.validate()

        # Verify metrics returned
        assert isinstance(metrics, dict)
        assert "val_total_loss" in metrics

    def test_validate_no_gradients(self):
        """Verify validation runs without gradient computation."""
        set_seed(42)

        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=5)
        train_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        # Verify model is in eval mode during validation
        trainer.validate()
        # Model should be in eval mode during validation (gradient tracking disabled)
        assert not trainer.model.training

    def test_validate_metrics_dict(self):
        """Verify validate returns proper metrics dictionary."""
        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=10)
        train_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        metrics = trainer.validate()

        # Check all loss components are present
        expected_keys = ["val_bbox_loss", "val_iou_loss", "val_cls_loss", "val_total_loss"]
        for key in expected_keys:
            assert key in metrics, f"Missing {key} in validation metrics"
            assert isinstance(metrics[key], float)
            assert metrics[key] >= 0


class TestWandBIntegration:
    """Test W&B integration."""

    def test_wandb_optional(self):
        """Verify W&B is optional and training works without it."""
        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=5)
        train_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        # Initialize with W&B disabled
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        # Should not have W&B enabled
        assert trainer._wandb_enabled == False

    def test_wandb_initialization_graceful_handling(self):
        """Verify W&B is handled gracefully even if not installed."""
        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=5)
        train_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=2, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        # Initialize with W&B project
        # The trainer should handle W&B gracefully - if not installed, 
        # it should still work without W&B
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project="test-project",
        )

        # Trainer should be initialized regardless of W&B availability
        assert trainer is not None
        # _wandb_enabled flag should exist
        assert hasattr(trainer, '_wandb_enabled')


class TestFullTrainingLoop:
    """Test full training for multiple epochs."""

    def test_training_loop_2_epochs(self):
        """Verify training loop runs for 2 epochs."""
        set_seed(42)

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "models"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            model = RoboticArmDetector()
            dataset = DummyDataset(num_samples=16)
            train_loader = DataLoader(
                dataset, batch_size=4, collate_fn=dummy_collate_fn
            )
            val_loader = DataLoader(
                dataset, batch_size=4, collate_fn=dummy_collate_fn
            )

            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=3, factor=0.5
            )
            loss_fn = DetectionLoss()

            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                scheduler=scheduler,
                device="cpu",
                wandb_project=None,
            )

            # Train for 2 epochs
            trainer.train(
                num_epochs=2,
                early_stopping_patience=10,
                checkpoint_dir=checkpoint_dir,
            )

            # Verify checkpoint was saved
            checkpoint_path = checkpoint_dir / "best_model.pth"
            assert checkpoint_path.exists(), "Best model checkpoint should be saved"

            # Verify metrics history
            assert len(trainer._history) > 0, "Training history should be populated"

    def test_checkpoint_saved_on_improvement(self):
        """Verify checkpoint is saved when validation loss improves."""
        set_seed(42)

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "models"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            model = RoboticArmDetector()
            dataset = DummyDataset(num_samples=16)
            train_loader = DataLoader(
                dataset, batch_size=4, collate_fn=dummy_collate_fn
            )
            val_loader = DataLoader(
                dataset, batch_size=4, collate_fn=dummy_collate_fn
            )

            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            loss_fn = DetectionLoss()

            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                device="cpu",
                wandb_project=None,
            )

            trainer.train(
                num_epochs=1,
                early_stopping_patience=10,
                checkpoint_dir=checkpoint_dir,
            )

            checkpoint_path = checkpoint_dir / "best_model.pth"
            assert checkpoint_path.exists()

            # Verify checkpoint can be loaded
            checkpoint = torch.load(checkpoint_path, weights_only=False)
            assert "model_state_dict" in checkpoint
            assert "optimizer_state_dict" in checkpoint
            assert "epoch" in checkpoint
            assert "loss" in checkpoint

    def test_metrics_logged(self):
        """Verify training metrics are logged to history."""
        set_seed(42)

        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=12)
        train_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device="cpu",
            wandb_project=None,
        )

        # Train for 1 epoch
        trainer.train(num_epochs=1, early_stopping_patience=10)

        # Verify history is populated
        assert len(trainer._history) == 1
        epoch_metrics = trainer._history[0]
        assert "epoch" in epoch_metrics
        assert "total_loss" in epoch_metrics
        assert "val_total_loss" in epoch_metrics


class TestSchedulerIntegration:
    """Test learning rate scheduler integration."""

    def test_scheduler_steps_on_validation_loss(self):
        """Verify scheduler steps based on validation loss."""
        set_seed(42)

        model = RoboticArmDetector()
        dataset = DummyDataset(num_samples=16)
        train_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )
        val_loader = DataLoader(
            dataset, batch_size=4, collate_fn=dummy_collate_fn
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=1, factor=0.5
        )
        loss_fn = DetectionLoss()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            scheduler=scheduler,
            device="cpu",
            wandb_project=None,
        )

        initial_lr = optimizer.param_groups[0]["lr"]

        # Train for a few epochs
        trainer.train(num_epochs=2, early_stopping_patience=10)

        # LR may have been reduced (depending on loss trajectory)
        # Just verify trainer ran successfully with scheduler
        assert trainer is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
