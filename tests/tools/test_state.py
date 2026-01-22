# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for state management tools.

Key invariants:
1. Save operations return tinker:// paths
2. Load operations restore model state
"""


class TestStateSave:
    """Saving model state and weights."""

    async def test_save_training_state(self, patch_client) -> None:
        """Saves full training state with optimizer."""
        from tinker_mcp.tools.state import save_training_state

        result = await save_training_state(training_run_id="run-123", name="ckpt-001")

        assert result.success is True
        patch_client.save_state.assert_called_once()

    async def test_save_weights_for_sampling(self, patch_client) -> None:
        """Saves weights optimized for inference."""
        from tinker_mcp.tools.state import save_weights_for_sampling

        result = await save_weights_for_sampling(training_run_id="run-123", name="sampler-001")

        assert result.success is True
        patch_client.save_weights_for_sampler.assert_called_once()


class TestStateLoad:
    """Loading model state from checkpoints."""

    async def test_load_training_state(self, patch_client) -> None:
        """Loads weights without optimizer state."""
        from tinker_mcp.tools.state import load_training_state

        result = await load_training_state(training_run_id="run-123", tinker_path="tinker://run-old/weights/000")

        assert result.success is True
        patch_client.load_state.assert_called_once()

    async def test_load_training_state_with_optimizer(self, patch_client) -> None:
        """Loads weights with optimizer state for continued training."""
        from tinker_mcp.tools.state import load_training_state_with_optimizer

        result = await load_training_state_with_optimizer(
            training_run_id="run-123", tinker_path="tinker://run-old/weights/000"
        )

        assert result.success is True
        patch_client.load_state_with_optimizer.assert_called_once()
