"""
Unit tests for Chapter 1: Project Setup and Environment
Run with: pytest tests/test_chapter_01.py -v
"""
import os
import sys
import pytest
import torch
import random
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nanochat.common import (
    autodetect_device_type,
    is_ddp,
    get_dist_info,
    set_seed,
    print0
)


class TestAutodetectDeviceType:
    """Tests for autodetect_device_type function."""

    def test_returns_string(self):
        """Should return a string."""
        device = autodetect_device_type()
        assert isinstance(device, str), f"Expected str, got {type(device)}"

    def test_returns_valid_device(self):
        """Should return one of 'cuda', 'mps', or 'cpu'."""
        device = autodetect_device_type()
        assert device in ['cuda', 'mps', 'cpu'], f"Invalid device: {device}"

    def test_cuda_detection(self):
        """If CUDA is available, should return 'cuda'."""
        if torch.cuda.is_available():
            device = autodetect_device_type()
            assert device == 'cuda', f"CUDA available but returned {device}"

    def test_cpu_fallback(self):
        """If no GPU available, should return 'cpu' or 'mps'."""
        device = autodetect_device_type()
        # This test just ensures it returns something valid
        assert device in ['cuda', 'mps', 'cpu']

    def test_device_is_usable(self):
        """Returned device should be usable by PyTorch."""
        device = autodetect_device_type()
        try:
            tensor = torch.zeros(1, device=device)
            assert tensor.device.type == device.split(':')[0]
        except Exception as e:
            pytest.fail(f"Device {device} is not usable: {e}")


class TestIsDDP:
    """Tests for is_ddp function."""

    def test_returns_bool(self):
        """Should return a boolean."""
        result = is_ddp()
        assert isinstance(result, bool), f"Expected bool, got {type(result)}"

    def test_false_without_env_vars(self):
        """Should return False when RANK env var is not set."""
        # Save and clear environment
        old_rank = os.environ.pop('RANK', None)
        try:
            result = is_ddp()
            assert result is False, "Should return False without RANK env var"
        finally:
            # Restore environment
            if old_rank is not None:
                os.environ['RANK'] = old_rank

    def test_true_with_rank_env_var(self):
        """Should return True when RANK env var is set."""
        old_rank = os.environ.get('RANK')
        try:
            os.environ['RANK'] = '0'
            result = is_ddp()
            assert result is True, "Should return True with RANK env var"
        finally:
            if old_rank is not None:
                os.environ['RANK'] = old_rank
            else:
                os.environ.pop('RANK', None)


class TestGetDistInfo:
    """Tests for get_dist_info function."""

    def test_returns_tuple(self):
        """Should return a tuple of 3 integers."""
        result = get_dist_info()
        assert isinstance(result, tuple), f"Expected tuple, got {type(result)}"
        assert len(result) == 3, f"Expected 3 elements, got {len(result)}"

    def test_returns_integers(self):
        """All returned values should be integers."""
        rank, local_rank, world_size = get_dist_info()
        assert isinstance(rank, int), f"rank should be int, got {type(rank)}"
        assert isinstance(local_rank, int), f"local_rank should be int, got {type(local_rank)}"
        assert isinstance(world_size, int), f"world_size should be int, got {type(world_size)}"

    def test_default_values_without_ddp(self):
        """Should return (0, 0, 1) when not in DDP mode."""
        # Clear DDP environment variables
        old_vars = {}
        for var in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE']:
            old_vars[var] = os.environ.pop(var, None)

        try:
            rank, local_rank, world_size = get_dist_info()
            assert rank == 0, f"rank should be 0, got {rank}"
            assert local_rank == 0, f"local_rank should be 0, got {local_rank}"
            assert world_size == 1, f"world_size should be 1, got {world_size}"
        finally:
            # Restore environment
            for var, val in old_vars.items():
                if val is not None:
                    os.environ[var] = val

    def test_reads_env_vars(self):
        """Should read values from environment variables when set."""
        old_vars = {}
        for var in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE']:
            old_vars[var] = os.environ.get(var)

        try:
            os.environ['RANK'] = '2'
            os.environ['LOCAL_RANK'] = '1'
            os.environ['WORLD_SIZE'] = '4'

            rank, local_rank, world_size = get_dist_info()
            assert rank == 2, f"rank should be 2, got {rank}"
            assert local_rank == 1, f"local_rank should be 1, got {local_rank}"
            assert world_size == 4, f"world_size should be 4, got {world_size}"
        finally:
            for var, val in old_vars.items():
                if val is not None:
                    os.environ[var] = val
                else:
                    os.environ.pop(var, None)


class TestSetSeed:
    """Tests for set_seed function."""

    def test_no_return_value(self):
        """Should not return anything (or return None)."""
        result = set_seed(42)
        assert result is None, f"Expected None, got {result}"

    def test_torch_reproducibility(self):
        """Setting same seed should produce same random numbers in PyTorch."""
        set_seed(42)
        a = torch.rand(10)

        set_seed(42)
        b = torch.rand(10)

        assert torch.allclose(a, b), "Same seed should produce same random numbers"

    def test_python_random_reproducibility(self):
        """Setting same seed should produce same random numbers in Python random."""
        set_seed(42)
        a = [random.random() for _ in range(10)]

        set_seed(42)
        b = [random.random() for _ in range(10)]

        assert a == b, "Same seed should produce same random numbers"

    def test_numpy_reproducibility(self):
        """Setting same seed should produce same random numbers in NumPy."""
        set_seed(42)
        a = np.random.rand(10)

        set_seed(42)
        b = np.random.rand(10)

        assert np.allclose(a, b), "Same seed should produce same random numbers"

    def test_different_seeds_produce_different_results(self):
        """Different seeds should produce different random numbers."""
        set_seed(42)
        a = torch.rand(10)

        set_seed(123)
        b = torch.rand(10)

        assert not torch.allclose(a, b), "Different seeds should produce different numbers"


class TestPrint0:
    """Tests for print0 function."""

    def test_prints_on_rank_0(self, capsys):
        """Should print when rank is 0."""
        # Ensure we're rank 0
        old_rank = os.environ.pop('RANK', None)
        try:
            print0("test message")
            captured = capsys.readouterr()
            assert "test message" in captured.out, "Should print on rank 0"
        finally:
            if old_rank is not None:
                os.environ['RANK'] = old_rank

    def test_silent_on_other_ranks(self, capsys):
        """Should not print when rank is not 0."""
        old_rank = os.environ.get('RANK')
        try:
            os.environ['RANK'] = '1'
            print0("test message")
            captured = capsys.readouterr()
            assert "test message" not in captured.out, "Should not print on rank > 0"
        finally:
            if old_rank is not None:
                os.environ['RANK'] = old_rank
            else:
                os.environ.pop('RANK', None)

    def test_multiple_arguments(self, capsys):
        """Should handle multiple arguments like print()."""
        old_rank = os.environ.pop('RANK', None)
        try:
            print0("hello", "world", 123)
            captured = capsys.readouterr()
            assert "hello" in captured.out
            assert "world" in captured.out
            assert "123" in captured.out
        finally:
            if old_rank is not None:
                os.environ['RANK'] = old_rank

    def test_kwargs(self, capsys):
        """Should handle kwargs like print()."""
        old_rank = os.environ.pop('RANK', None)
        try:
            print0("hello", end="!")
            captured = capsys.readouterr()
            assert captured.out.endswith("!"), f"Expected to end with '!', got: {repr(captured.out)}"
        finally:
            if old_rank is not None:
                os.environ['RANK'] = old_rank


# Integration tests
class TestIntegration:
    """Integration tests combining multiple functions."""

    def test_device_and_seed(self):
        """Should be able to create reproducible tensors on detected device."""
        device = autodetect_device_type()
        set_seed(42)

        # Create tensor on detected device
        tensor1 = torch.rand(5, device=device)

        set_seed(42)
        tensor2 = torch.rand(5, device=device)

        assert torch.allclose(tensor1, tensor2), "Reproducibility should work on detected device"

    def test_full_workflow(self, capsys):
        """Test typical usage pattern."""
        # Detect device
        device = autodetect_device_type()
        assert device in ['cuda', 'mps', 'cpu']

        # Check if distributed
        distributed = is_ddp()
        rank, local_rank, world_size = get_dist_info()

        # Set seed for reproducibility
        set_seed(42)

        # Print status (only on rank 0)
        print0(f"Using device: {device}")

        # Verify behavior
        if not distributed:
            captured = capsys.readouterr()
            assert device in captured.out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])