# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for training tools.

Key invariants:
1. Training runs return valid IDs
2. Forward/backward operations accept data batches
3. Optimizer steps update model weights
"""


class TestTrainingCreation:
    """Tools for creating new training runs."""

    async def test_create_lora_training(self, patch_client) -> None:
        """Creates a new LoRA training run."""
        from tinker_mcp.tools.training import create_lora_training

        result = await create_lora_training(base_model="Qwen/Qwen3-8B", rank=32)

        assert result.success is True
        assert result.data.training_run_id == "run-123"
        assert result.data.base_model == "Qwen/Qwen3-8B"
        patch_client.create_lora_training_client.assert_called_once()

    async def test_create_training_from_checkpoint(self, patch_client) -> None:
        """Creates training run from existing checkpoint."""
        from tinker_mcp.tools.training import create_training_from_checkpoint

        result = await create_training_from_checkpoint(tinker_path="tinker://run-old/weights/000")

        assert result.success is True
        assert result.data.training_run_id == "run-456"
        patch_client.create_training_client_from_state.assert_called_once()


class TestTrainingOperations:
    """Forward, backward, and optimizer operations."""

    async def test_training_forward(self, patch_client) -> None:
        """Forward pass computes loss."""
        from tinker_mcp.tools.training import training_forward

        result = await training_forward(training_run_id="run-123", data=[{"model_input": {"tokens": [1, 2, 3]}}])

        assert result.success is True
        patch_client.forward.assert_called_once()

    async def test_training_forward_backward(self, patch_client) -> None:
        """Forward-backward pass computes gradients."""
        from tinker_mcp.tools.training import training_forward_backward

        result = await training_forward_backward(
            training_run_id="run-123", data=[{"model_input": {"tokens": [1, 2, 3]}}]
        )

        assert result.success is True
        patch_client.forward_backward.assert_called_once()

    async def test_training_optim_step(self, patch_client) -> None:
        """Optimizer step updates weights."""
        from tinker_mcp.tools.training import training_optim_step

        result = await training_optim_step(training_run_id="run-123", learning_rate=1e-4)

        assert result.success is True
        patch_client.optim_step.assert_called_once()


class TestTrainingInfo:
    """Training run information retrieval."""

    async def test_get_training_info(self, patch_client) -> None:
        """Returns model architecture and config."""
        from tinker_mcp.tools.training import get_training_info

        result = await get_training_info(training_run_id="run-123")

        assert result.success is True
        patch_client.get_training_info.assert_called_once_with("run-123")
