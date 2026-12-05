"""
Tests for the TrainingConfig dataclass.
"""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.train import TrainingConfig


class TestTrainingConfigDefaults:
    """Test default values and instantiation."""

    def test_instantiate_with_defaults(self):
        """Test creating TrainingConfig with default values."""
        config = TrainingConfig()
        assert config.num_epochs == 50
        assert config.learning_rate == 0.001
        assert config.batch_size == 32
        assert config.optimizer == "Adam"
        assert config.scheduler == "ReduceLROnPlateau"
        assert config.checkpoint_dir == Path("models")
        assert config.log_dir == Path("logs")

    def test_instantiate_with_custom_values(self):
        """Test creating TrainingConfig with custom values."""
        config = TrainingConfig(
            num_epochs=100,
            learning_rate=0.01,
            batch_size=16,
            optimizer="SGD",
        )
        assert config.num_epochs == 100
        assert config.learning_rate == 0.01
        assert config.batch_size == 16
        assert config.optimizer == "SGD"

    def test_device_defaults_to_cuda_if_available(self):
        """Test that device defaults to CUDA if available, else CPU."""
        config = TrainingConfig()
        assert config.device in ["cuda", "cpu"]

    def test_loss_weights(self):
        """Test loss weight settings."""
        config = TrainingConfig(
            lambda_bbox=2.0,
            lambda_iou=1.5,
            lambda_cls=0.5,
        )
        assert config.lambda_bbox == 2.0
        assert config.lambda_iou == 1.5
        assert config.lambda_cls == 0.5


class TestTrainingConfigFromYaml:
    """Test loading configuration from YAML files."""

    def test_from_yaml_basic(self):
        """Test loading a basic YAML configuration."""
        yaml_content = {
            "training": {
                "num_epochs": 100,
                "learning_rate": 0.01,
                "optimizer": "Adam",
            },
            "dataloader": {
                "batch_size": 16,
                "num_workers": 2,
            },
            "reproducibility": {
                "random_seed": 123,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(yaml_content, f)
            temp_path = Path(f.name)

        try:
            config = TrainingConfig.from_yaml(temp_path)
            assert config.num_epochs == 100
            assert config.learning_rate == 0.01
            assert config.batch_size == 16
            assert config.random_seed == 123
        finally:
            temp_path.unlink()

    def test_from_yaml_all_sections(self):
        """Test loading YAML with all supported sections."""
        yaml_content = {
            "training": {
                "num_epochs": 50,
                "learning_rate": 0.001,
                "optimizer": "Adam",
                "scheduler": "ReduceLROnPlateau",
                "scheduler_patience": 5,
                "scheduler_factor": 0.3,
                "early_stopping_patience": 10,
                "checkpoint_dir": "checkpoints",
                "loss_weights": {
                    "lambda_bbox": 1.5,
                    "lambda_iou": 1.0,
                    "lambda_cls": 0.5,
                },
            },
            "dataloader": {
                "batch_size": 32,
                "num_workers": 4,
                "pin_memory": True,
                "shuffle_train": True,
            },
            "paths": {
                "logs_dir": "my_logs",
                "models_dir": "my_models",
                "data_dir": "my_data",
            },
            "dataset": {
                "coco_annotations_path": "data/my_annotations.json",
                "image_root": "data/my_images",
            },
            "reproducibility": {
                "random_seed": 42,
                "deterministic": True,
                "cudnn_benchmark": False,
            },
            "wandb": {
                "project": "my-project",
                "entity": "my-entity",
                "tags": ["tag1", "tag2"],
                "disabled": False,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(yaml_content, f)
            temp_path = Path(f.name)

        try:
            config = TrainingConfig.from_yaml(temp_path)
            assert config.num_epochs == 50
            assert config.learning_rate == 0.001
            assert config.batch_size == 32
            assert config.lambda_bbox == 1.5
            assert config.lambda_iou == 1.0
            assert config.lambda_cls == 0.5
            assert config.checkpoint_dir == Path("checkpoints")
            assert config.log_dir == Path("my_logs")
            assert config.random_seed == 42
            assert config.wandb_project == "my-project"
            assert config.wandb_entity == "my-entity"
            assert config.wandb_tags == ["tag1", "tag2"]
        finally:
            temp_path.unlink()

    def test_from_yaml_missing_sections(self):
        """Test that missing YAML sections fall back to defaults."""
        yaml_content = {
            "training": {
                "num_epochs": 25,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(yaml_content, f)
            temp_path = Path(f.name)

        try:
            config = TrainingConfig.from_yaml(temp_path)
            assert config.num_epochs == 25
            # Verify defaults are applied to missing sections
            assert config.batch_size == 32
            assert config.learning_rate == 0.001
            assert config.random_seed == 42
        finally:
            temp_path.unlink()

    def test_from_yaml_file_not_found(self):
        """Test that FileNotFoundError is raised for missing file."""
        with pytest.raises(FileNotFoundError):
            TrainingConfig.from_yaml("nonexistent_config.yaml")

    def test_from_yaml_empty_file(self):
        """Test loading an empty YAML file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("")
            temp_path = Path(f.name)

        try:
            config = TrainingConfig.from_yaml(temp_path)
            # All defaults should be applied
            assert config.num_epochs == 50
            assert config.batch_size == 32
        finally:
            temp_path.unlink()


class TestTrainingConfigSerialization:
    """Test to_dict() and __str__() methods."""

    def test_to_dict(self):
        """Test that to_dict() returns all fields as strings/primitives."""
        config = TrainingConfig(
            num_epochs=100,
            learning_rate=0.01,
            batch_size=16,
        )
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert config_dict["num_epochs"] == 100
        assert config_dict["learning_rate"] == 0.01
        assert config_dict["batch_size"] == 16
        # Verify Path objects are converted to strings
        assert isinstance(config_dict["checkpoint_dir"], str)
        assert isinstance(config_dict["log_dir"], str)

    def test_to_dict_contains_all_fields(self):
        """Test that to_dict() includes all configuration fields."""
        config = TrainingConfig()
        config_dict = config.to_dict()

        required_fields = [
            "num_epochs",
            "learning_rate",
            "batch_size",
            "checkpoint_dir",
            "log_dir",
            "device",
            "wandb_project",
            "lambda_bbox",
            "lambda_iou",
            "lambda_cls",
        ]
        for field in required_fields:
            assert field in config_dict

    def test_str_representation(self):
        """Test that __str__() returns a formatted string."""
        config = TrainingConfig()
        config_str = str(config)

        assert "TrainingConfig:" in config_str
        assert "Training Hyperparameters:" in config_str
        assert "DataLoader Settings:" in config_str
        assert "Loss Weights:" in config_str
        assert "Paths:" in config_str
        assert "Reproducibility:" in config_str
        assert "Weights & Biases:" in config_str

    def test_str_includes_values(self):
        """Test that __str__() includes actual configuration values."""
        config = TrainingConfig(num_epochs=42, batch_size=16)
        config_str = str(config)

        assert "num_epochs: 42" in config_str
        assert "batch_size: 16" in config_str


class TestTrainingConfigRealYaml:
    """Test loading from actual project config file."""

    def test_from_project_config(self):
        """Test loading from the project's config.yaml if it exists."""
        config_path = Path("config.yaml")
        if config_path.exists():
            config = TrainingConfig.from_yaml(config_path)
            # Verify that configuration was loaded
            assert config.num_epochs > 0
            assert config.batch_size > 0
            assert config.learning_rate > 0
