# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""State management tools (save/load weights and checkpoints)."""

from dedalus_mcp import tool
from dedalus_mcp.types import ToolAnnotations

from ._common import TinkerResult, _call, _client


@tool(
    description="Save full checkpoint (weights + optimizer). Use for resumption or experiments.",
    tags=["checkpoint", "write", "save", "optimizer", "resume"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def save_training_state(training_run_id: str, name: str) -> TinkerResult:
    """Save model weights and optimizer state.

    Args:
        training_run_id: Training session ID
        name: Checkpoint name (e.g., "step_1000", "epoch_5")

    Returns:
        TinkerResult with path and checkpoint_id

    """
    return await _call(_client().save_state, training_run_id=training_run_id, name=name)


@tool(
    description="Save lightweight checkpoint for inference. Use for deployment. Cannot resume training.",
    tags=["checkpoint", "sampling", "write", "save", "inference", "deploy"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def save_weights_for_sampling(training_run_id: str, name: str) -> TinkerResult:
    """Save weights optimized for inference/sampling.

    Args:
        training_run_id: Training session ID
        name: Checkpoint name

    Returns:
        TinkerResult with path to sampler weights

    """
    return await _call(_client().save_weights_for_sampler, training_run_id=training_run_id, name=name)


@tool(
    description="Load weights, reset optimizer. Use for new LR or fresh momentum.",
    tags=["checkpoint", "write", "load", "weights"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def load_training_state(training_run_id: str, tinker_path: str) -> TinkerResult:
    """Load model weights from a checkpoint.

    Note: Optimizer state will be reset.

    Args:
        training_run_id: Training session ID
        tinker_path: Path to checkpoint

    Returns:
        TinkerResult with success status

    """
    return await _call(_client().load_state, training_run_id=training_run_id, tinker_path=tinker_path)


@tool(
    description="Load weights + optimizer state. Use for exact resumption preserving momentum.",
    tags=["checkpoint", "write", "load", "optimizer", "resume"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def load_training_state_with_optimizer(training_run_id: str, tinker_path: str) -> TinkerResult:
    """Load model weights and optimizer state from checkpoint.

    Args:
        training_run_id: Training session ID
        tinker_path: Path to checkpoint

    Returns:
        TinkerResult with success status

    """
    return await _call(_client().load_state_with_optimizer, training_run_id=training_run_id, tinker_path=tinker_path)


state_tools = [save_training_state, save_weights_for_sampling, load_training_state, load_training_state_with_optimizer]
