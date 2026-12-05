"""
Tests for reproducibility utilities in train.py.

**Validates: Requirements FR7.1 (Reproducibility & Logging)**
**Validates: Correctness Property CP6 (LLM Auditor Determinism)**
"""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.train import set_seed


class TestSetSeed:
    """Test suite for the set_seed() function."""

    def test_set_seed_fixes_random_module(self):
        """Test that set_seed fixes Python's random module seed."""
        set_seed(42)
        val1 = random.random()
        
        set_seed(42)
        val2 = random.random()
        
        assert val1 == val2, "set_seed should fix Python's random module"

    def test_set_seed_fixes_numpy_seed(self):
        """Test that set_seed fixes NumPy's random seed."""
        set_seed(42)
        arr1 = np.random.randn(5)
        
        set_seed(42)
        arr2 = np.random.randn(5)
        
        np.testing.assert_array_equal(arr1, arr2, err_msg="set_seed should fix NumPy seed")

    def test_set_seed_fixes_torch_seed(self):
        """Test that set_seed fixes PyTorch's random seed (CPU)."""
        set_seed(42)
        tensor1 = torch.randn(5)
        
        set_seed(42)
        tensor2 = torch.randn(5)
        
        torch.testing.assert_close(tensor1, tensor2, msg="set_seed should fix PyTorch CPU seed")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_set_seed_fixes_cuda_seed(self):
        """Test that set_seed fixes CUDA seed."""
        set_seed(42)
        # Generate tensors on CUDA
        tensor1 = torch.randn(5, device='cuda')
        
        set_seed(42)
        tensor2 = torch.randn(5, device='cuda')
        
        torch.testing.assert_close(tensor1, tensor2, msg="set_seed should fix CUDA seed")

    def test_set_seed_enables_determinism(self):
        """Test that set_seed enables deterministic algorithms in cuDNN."""
        set_seed(42)
        # After set_seed, cudnn.deterministic should be True
        assert torch.backends.cudnn.deterministic is True, \
            "set_seed should enable cudnn.deterministic"
        
    def test_set_seed_disables_benchmark(self):
        """Test that set_seed disables cuDNN benchmarking."""
        set_seed(42)
        # After set_seed, cudnn.benchmark should be False
        assert torch.backends.cudnn.benchmark is False, \
            "set_seed should disable cudnn.benchmark"

    def test_set_seed_different_seeds_produce_different_values(self):
        """Test that different seeds produce different random values."""
        set_seed(42)
        val1 = random.random()
        
        set_seed(123)
        val2 = random.random()
        
        assert val1 != val2, "Different seeds should produce different values"

    def test_set_seed_reproducible_sequence(self):
        """Test that set_seed enables reproducible sequences."""
        set_seed(42)
        sequence1 = [random.random() for _ in range(10)]
        
        set_seed(42)
        sequence2 = [random.random() for _ in range(10)]
        
        assert sequence1 == sequence2, "set_seed should enable reproducible sequences"

    def test_set_seed_cross_library_reproducibility(self):
        """Test reproducibility across random, numpy, and torch."""
        set_seed(42)
        py_val = random.random()
        np_val = np.random.randn(1).item()
        torch_val = torch.randn(1).item()
        
        set_seed(42)
        py_val2 = random.random()
        np_val2 = np.random.randn(1).item()
        torch_val2 = torch.randn(1).item()
        
        assert py_val == py_val2
        assert np_val == np_val2
        assert torch_val == torch_val2

    def test_set_seed_with_torch_inference(self):
        """Test that model inference is reproducible with set_seed."""
        # Create a simple model
        model = torch.nn.Linear(10, 5)
        
        # First inference run
        set_seed(42)
        input_tensor1 = torch.randn(1, 10)
        with torch.no_grad():
            output1 = model(input_tensor1)
        
        # Second inference run with same seed
        set_seed(42)
        input_tensor2 = torch.randn(1, 10)
        with torch.no_grad():
            output2 = model(input_tensor2)
        
        # Both inputs and outputs should be identical
        torch.testing.assert_close(input_tensor1, input_tensor2)
        torch.testing.assert_close(output1, output2)

    def test_set_seed_default_value(self):
        """Test that set_seed accepts default seed value of 42."""
        set_seed()  # Call without arguments - should use default seed=42
        val1 = random.random()
        
        set_seed()  # Call again with default
        val2 = random.random()
        
        assert val1 == val2, "Default seed should enable reproducibility"

    def test_set_seed_custom_seed_values(self):
        """Test set_seed with various custom seed values."""
        for seed_value in [0, 1, 42, 123, 999, 2**31 - 1]:
            set_seed(seed_value)
            val1 = random.random()
            
            set_seed(seed_value)
            val2 = random.random()
            
            assert val1 == val2, f"set_seed({seed_value}) should be reproducible"

    def test_set_seed_isolation(self):
        """Test that set_seed properly isolates randomness between calls."""
        set_seed(42)
        # Generate some random values
        for _ in range(5):
            random.random()
        
        # Reset to same seed
        set_seed(42)
        val1 = random.random()
        
        # Reset again
        set_seed(42)
        val2 = random.random()
        
        assert val1 == val2, "set_seed should allow proper isolation between calls"


class TestReproducibilityIntegration:
    """Integration tests for reproducibility across components."""

    def test_model_training_determinism(self):
        """Test that training forward passes are deterministic."""
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 20),
            torch.nn.ReLU(),
            torch.nn.Linear(20, 5)
        )
        
        # Create input data
        set_seed(42)
        input1 = torch.randn(8, 10)
        set_seed(42)
        input2 = torch.randn(8, 10)
        
        # First forward pass
        model.eval()
        with torch.no_grad():
            output1 = model(input1)
        
        # Second forward pass (should be identical if inputs are identical)
        with torch.no_grad():
            output2 = model(input2)
        
        torch.testing.assert_close(output1, output2)

    def test_dataloader_determinism(self):
        """Test that DataLoader produces deterministic batches with set_seed."""
        # Create a simple dataset
        from torch.utils.data import TensorDataset, DataLoader
        
        set_seed(42)
        dataset = TensorDataset(torch.randn(100, 10))
        loader1 = DataLoader(dataset, batch_size=16, shuffle=True)
        batches1 = [batch for batch, in loader1]
        
        # Create same dataset and loader with same seed
        set_seed(42)
        dataset = TensorDataset(torch.randn(100, 10))
        loader2 = DataLoader(dataset, batch_size=16, shuffle=True)
        batches2 = [batch for batch, in loader2]
        
        # All batches should be identical
        for b1, b2 in zip(batches1, batches2):
            torch.testing.assert_close(b1, b2)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_operations_determinism(self):
        """Test that CUDA operations are deterministic."""
        set_seed(42)
        a = torch.randn(100, 100, device='cuda')
        b = torch.randn(100, 100, device='cuda')
        result1 = torch.matmul(a, b)
        
        set_seed(42)
        a = torch.randn(100, 100, device='cuda')
        b = torch.randn(100, 100, device='cuda')
        result2 = torch.matmul(a, b)
        
        torch.testing.assert_close(result1, result2)
