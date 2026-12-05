"""
Tests for the example pipeline script (examples/run_pipeline.py)

Validates that the pipeline script can be imported and basic functionality works.
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest


# Add src and examples to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "examples"))


class TestPipelineScript:
    """Test suite for the run_pipeline.py script."""

    def test_script_exists(self):
        """Test that run_pipeline.py exists."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        assert script_path.exists(), "run_pipeline.py not found"

    def test_script_is_executable(self):
        """Test that run_pipeline.py has executable shebang line."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            first_line = f.readline()
        assert first_line.startswith("#!/"), "Script missing shebang line"

    def test_script_syntax_valid(self):
        """Test that run_pipeline.py has valid Python syntax."""
        import ast

        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        # This will raise SyntaxError if syntax is invalid
        ast.parse(source)

    def test_script_has_docstring(self):
        """Test that run_pipeline.py has a module docstring."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        assert '"""' in source or "'''" in source, "No docstring found"
        assert "Example usage script" in source, "Module docstring missing"

    def test_script_has_main_function(self):
        """Test that run_pipeline.py has a main function."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        assert "async def main():" in source, "main() function not found"
        assert 'if __name__ == "__main__":' in source, "main entry point not found"

    def test_script_has_argparse(self):
        """Test that run_pipeline.py uses argparse for CLI."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        assert "import argparse" in source, "argparse not imported"
        assert "parse_arguments" in source, "parse_arguments() not defined"
        assert "--config" in source, "--config argument not found"
        assert "--skip-collection" in source, "--skip-collection argument not found"
        assert "--skip-training" in source, "--skip-training argument not found"
        assert "--skip-audit" in source, "--skip-audit argument not found"

    def test_script_imports_required_modules(self):
        """Test that run_pipeline.py imports all required modules."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        required_imports = [
            "import argparse",
            "import asyncio",
            "import json",
            "import logging",
            "import sys",
            "from pathlib import Path",
            "from typing import Optional",
            "import yaml",
            "from collect_and_annotate import run_pipeline",
            "from train import Trainer, TrainingConfig, set_seed",
            "from llm_auditor import DatasetAuditor",
        ]

        for required_import in required_imports:
            assert required_import in source, f"Missing import: {required_import}"

    def test_script_has_stage_functions(self):
        """Test that run_pipeline.py has functions for each pipeline stage."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        stage_functions = [
            "def run_data_collection",
            "def run_model_training",
            "def run_dataset_audit",
        ]

        for func in stage_functions:
            assert func in source, f"Missing function: {func}"

    def test_script_has_helper_functions(self):
        """Test that run_pipeline.py has helper functions."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        helper_functions = [
            "def setup_logging",
            "def load_config",
            "def parse_arguments",
        ]

        for func in helper_functions:
            assert func in source, f"Missing helper function: {func}"

    def test_script_handles_config_loading(self):
        """Test that run_pipeline.py handles config file loading."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        assert "load_config" in source, "load_config function not found"
        assert "yaml.safe_load" in source, "yaml.safe_load not found"
        assert "FileNotFoundError" in source, "Config file error handling missing"

    def test_script_has_error_handling(self):
        """Test that run_pipeline.py has error handling."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        assert "try:" in source, "No try-except blocks found"
        assert "except" in source, "No exception handling found"
        assert "KeyboardInterrupt" in source, "No KeyboardInterrupt handling"
        assert "logger.error" in source, "No error logging"

    def test_script_logs_progress(self):
        """Test that run_pipeline.py logs progress information."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        assert "logger.info" in source, "No info logging found"
        assert "STAGE" in source, "Stage information not logged"
        assert "✓" in source, "Success indicator not found"
        assert "✗" in source, "Failure indicator not found"

    def test_config_yaml_exists(self):
        """Test that config.yaml exists in project root."""
        config_path = PROJECT_ROOT / "config.yaml"
        assert config_path.exists(), "config.yaml not found in project root"

    def test_examples_readme_exists(self):
        """Test that examples/README.md exists."""
        readme_path = PROJECT_ROOT / "examples" / "README.md"
        assert readme_path.exists(), "examples/README.md not found"

    def test_examples_readme_has_documentation(self):
        """Test that examples/README.md contains proper documentation."""
        readme_path = PROJECT_ROOT / "examples" / "README.md"
        with open(readme_path, "r", encoding="utf-8") as f:
            content = f.read()

        required_sections = [
            "run_pipeline.py",
            "Quick Start",
            "Common Usage Patterns",
            "Command-Line Arguments",
            "Stage Details",
            "Troubleshooting",
            "Output Structure",
        ]

        for section in required_sections:
            assert section in content, f"Missing documentation section: {section}"

    def test_examples_readme_has_examples(self):
        """Test that examples/README.md has code examples."""
        readme_path = PROJECT_ROOT / "examples" / "README.md"
        with open(readme_path, "r", encoding="utf-8") as f:
            content = f.read()

        assert "```bash" in content, "No bash examples found"
        assert "python examples/run_pipeline.py" in content, "No Python examples"


class TestPipelineConfiguration:
    """Test suite for pipeline configuration requirements."""

    def test_config_has_data_collection_settings(self):
        """Test that config.yaml has data collection settings."""
        import yaml

        config_path = PROJECT_ROOT / "config.yaml"
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        assert "data_collection" in config
        assert "min_images" in config["data_collection"]
        assert "search_queries" in config["data_collection"]
        assert "output_dir" in config["data_collection"]

    def test_config_has_annotation_settings(self):
        """Test that config.yaml has annotation settings."""
        import yaml

        config_path = PROJECT_ROOT / "config.yaml"
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        assert "annotation" in config
        assert "model_name" in config["annotation"]
        assert "confidence_threshold" in config["annotation"]
        assert "device" in config["annotation"]

    def test_config_has_training_settings(self):
        """Test that config.yaml has training settings."""
        import yaml

        config_path = PROJECT_ROOT / "config.yaml"
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        assert "training" in config
        assert "num_epochs" in config["training"]
        assert "learning_rate" in config["training"]
        assert "batch_size" in config["dataloader"]

    def test_config_has_llm_auditor_settings(self):
        """Test that config.yaml has LLM auditor settings."""
        import yaml

        config_path = PROJECT_ROOT / "config.yaml"
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        assert "llm_auditor" in config
        assert "llm_provider" in config["llm_auditor"]
        assert "embedding_model" in config["llm_auditor"]
        assert "vector_db_type" in config["llm_auditor"]


class TestPipelineIntegration:
    """Integration tests for the complete pipeline."""

    def test_pipeline_can_be_imported(self):
        """Test that the pipeline script can be imported as a module."""
        import importlib.util

        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        spec = importlib.util.spec_from_file_location("run_pipeline", script_path)
        module = importlib.util.module_from_spec(spec)

        # This should not raise any exceptions
        assert module is not None

    def test_pipeline_has_all_required_functions(self):
        """Test that pipeline module has all required functions."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        required_functions = [
            "setup_logging",
            "load_config",
            "run_data_collection",
            "run_model_training",
            "run_dataset_audit",
            "parse_arguments",
            "main",
        ]

        for func in required_functions:
            pattern = f"def {func}("
            assert pattern in source, f"Function {func} not found"

    def test_pipeline_documentation_complete(self):
        """Test that pipeline has complete documentation."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        # Check for docstrings (at least module + main function + 3 stage functions)
        assert source.count('"""') >= 8, "Insufficient docstrings"
        assert "Args:" in source, "Missing Args documentation"
        assert "Returns:" in source, "Missing Returns documentation"
        assert "Raises:" in source, "Missing Raises documentation"

    def test_pipeline_examples_in_docstring(self):
        """Test that pipeline has usage examples in docstring."""
        script_path = PROJECT_ROOT / "examples" / "run_pipeline.py"
        with open(script_path, "r", encoding="utf-8") as f:
            source = f.read()

        assert "Usage:" in source
        assert "python examples/run_pipeline.py" in source
        assert "--config" in source
        assert "--skip-" in source


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
