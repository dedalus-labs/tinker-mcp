# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Training session management and training operations tools."""

from typing import Any

from dedalus_mcp import HttpMethod, tool
from dedalus_mcp.types import ToolAnnotations

from tinker_mcp.tinker_types import (
    AdamParams,
    CreateModelRequest,
    ForwardBackwardCustomRequest,
    ForwardBackwardRequest,
    LoraConfig,
    ModelIdRequest,
    OptimStepRequest,
)

from ._common import TinkerResult, _req


# --- Session management ---


@tool(
    description="Start LoRA fine-tuning from base model. Use FIRST. See get_recommended_lr for optimal LR.",
    tags=["training", "session", "write", "start"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def create_lora_training(
    base_model: str,
    rank: int = 32,
    seed: int | None = None,
    train_mlp: bool = True,
    train_attn: bool = True,
    train_unembed: bool = False,
    user_metadata: dict[str, Any] | None = None,
) -> TinkerResult:
    """Create a new LoRA training session.

    Args:
        base_model: Base model identifier (e.g., "Qwen/Qwen3-8B")
        rank: LoRA rank - controls capacity (default: 32)
        seed: Random seed for reproducible initialization
        train_mlp: Apply LoRA to MLP layers (default: True)
        train_attn: Apply LoRA to attention layers (default: True)
        train_unembed: Apply LoRA to unembedding layer (default: False)
        user_metadata: Custom annotations for this training run

    Returns:
        TinkerResult with training_run_id

    """
    lora_config = LoraConfig(
        rank=rank,
        seed=seed,
        train_mlp=train_mlp,
        train_attn=train_attn,
        train_unembed=train_unembed,
    )
    request = CreateModelRequest(
        base_model=base_model,
        lora_config=lora_config,
        user_metadata=user_metadata,
    )
    return await _req(HttpMethod.POST, "/api/v1/create_model", body=request.model_dump(exclude_none=True))


@tool(
    description="Resume training from checkpoint, resetting optimizer. Use for new hyperparameters.",
    tags=["training", "session", "write", "resume", "checkpoint"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def create_training_from_checkpoint(
    tinker_path: str, user_metadata: dict[str, Any] | None = None
) -> TinkerResult:
    """Create training session from saved checkpoint (weights only).

    The optimizer state will be reset, starting with fresh momentum.

    Args:
        tinker_path: Path to checkpoint (e.g., "tinker://run-id/weights/000")
        user_metadata: Custom annotations

    Returns:
        TinkerResult with training_run_id

    """
    request = CreateModelRequest(
        model_path=tinker_path,
        load_optimizer=False,
        user_metadata=user_metadata,
    )
    return await _req(HttpMethod.POST, "/api/v1/create_model", body=request.model_dump(exclude_none=True))


@tool(
    description="Resume training preserving optimizer momentum. Use for exact resumption after interruption.",
    tags=["training", "session", "write", "resume", "checkpoint", "optimizer"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def create_training_from_checkpoint_with_optimizer(
    tinker_path: str, user_metadata: dict[str, Any] | None = None
) -> TinkerResult:
    """Create training session preserving both weights and optimizer state.

    Use this for exact training resumption without momentum loss.

    Args:
        tinker_path: Path to checkpoint
        user_metadata: Custom annotations

    Returns:
        TinkerResult with training_run_id

    """
    request = CreateModelRequest(
        model_path=tinker_path,
        load_optimizer=True,
        user_metadata=user_metadata,
    )
    return await _req(HttpMethod.POST, "/api/v1/create_model", body=request.model_dump(exclude_none=True))


# --- Training operations ---


@tool(
    description="Compute loss only (no gradients). Use for validation during training.",
    tags=["training", "forward", "read", "eval", "validation"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def training_forward(
    training_run_id: str, data: list[dict], loss_fn: str = "cross_entropy", loss_config: dict[str, Any] | None = None
) -> TinkerResult:
    """Execute forward pass without gradient computation.

    Useful for validation/evaluation during training.

    Args:
        training_run_id: Training session ID
        data: List of training examples with model_input and loss_fn_inputs
        loss_fn: Loss function (cross_entropy, ppo, importance_sampling, cispo, dro)
        loss_config: Optional loss-specific configuration

    Returns:
        TinkerResult with loss_sum and metrics

    """
    request = ForwardBackwardRequest(
        model_id=training_run_id,
        data=data,
        loss_fn=loss_fn,
        loss_config=loss_config,
    )
    return await _req(HttpMethod.POST, "/api/v1/forward", body=request.model_dump(exclude_none=True))


@tool(
    description="CORE: Compute gradients for batch. Call optim_step after. Supports cross_entropy/ppo/cispo/dro.",
    tags=["training", "backward", "write", "gradients", "sl", "rl"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def training_forward_backward(
    training_run_id: str, data: list[dict], loss_fn: str = "cross_entropy", loss_config: dict[str, Any] | None = None
) -> TinkerResult:
    """Execute forward-backward pass to compute gradients.

    This is the primary training operation for computing gradients.

    Args:
        training_run_id: Training session ID
        data: Training examples with model_input and loss_fn_inputs
        loss_fn: Loss function (cross_entropy, ppo, importance_sampling, cispo, dro)
        loss_config: Loss-specific config (e.g., clip thresholds for PPO)

    Returns:
        TinkerResult with loss_sum, logprobs, and metrics

    """
    request = ForwardBackwardRequest(
        model_id=training_run_id,
        data=data,
        loss_fn=loss_fn,
        loss_config=loss_config,
    )
    return await _req(HttpMethod.POST, "/api/v1/forward_backward", body=request.model_dump(exclude_none=True))


@tool(
    description="Custom PyTorch loss (DPO, etc). Requires --extra cpu. Prefer forward_backward for standard losses.",
    tags=["training", "backward", "write", "advanced", "custom", "dpo", "pytorch"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def training_forward_backward_custom(training_run_id: str, data: list[dict], loss_fn_code: str) -> TinkerResult:
    """Execute forward-backward with a custom loss function defined in Python.

    The loss_fn_code must define a function named `loss_fn` with signature:
        def loss_fn(data: list, logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict]

    The logprobs are PyTorch tensors with requires_grad=True. Your function should
    compute a scalar loss using PyTorch operations and return (loss, metrics_dict).

    Example loss_fn_code:
        '''
        def loss_fn(data, logprobs):
            import torch
            # Custom weighted loss - penalize longer sequences more
            weights = [1.0 / (len(lp) + 1) for lp in logprobs]
            weighted = [w * lp.mean() for w, lp in zip(weights, logprobs)]
            loss = -torch.mean(torch.stack(weighted))
            return loss, {"weighted_loss": loss.item()}
        '''

    Args:
        training_run_id: Training session ID
        data: Training examples with model_input and loss_fn_inputs
        loss_fn_code: Python code defining a `loss_fn` function

    Returns:
        TinkerResult with loss_sum and custom metrics

    """
    request = ForwardBackwardCustomRequest(
        model_id=training_run_id,
        data=data,
        loss_fn_code=loss_fn_code,
    )
    return await _req(HttpMethod.POST, "/api/v1/forward_backward_custom", body=request.model_dump())


@tool(
    description="Apply gradients to weights (Adam). Call AFTER forward_backward. Use get_recommended_lr for LR.",
    tags=["training", "optim", "write", "adam", "weights"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def training_optim_step(
    training_run_id: str,
    learning_rate: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    grad_clip_norm: float = 0.0,
) -> TinkerResult:
    """Update model parameters using Adam optimizer.

    Call this after forward_backward to apply gradients.

    Args:
        training_run_id: Training session ID
        learning_rate: Learning rate (default: 1e-4)
        beta1: First moment decay (default: 0.9)
        beta2: Second moment decay (default: 0.999)
        eps: Numerical stability constant (default: 1e-8)
        weight_decay: L2 regularization (default: 0.0)
        grad_clip_norm: Gradient clipping (0.0 = disabled)

    Returns:
        TinkerResult with optimization metrics

    """
    adam_params = AdamParams(
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
    )
    request = OptimStepRequest(model_id=training_run_id, adam_params=adam_params)
    return await _req(HttpMethod.POST, "/api/v1/optim_step", body=request.model_dump())


@tool(
    description="Get model info for a training session",
    tags=["training", "info", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_training_info(training_run_id: str) -> TinkerResult:
    """Get model architecture information.

    Args:
        training_run_id: Training run ID

    Returns:
        TinkerResult with arch, model_name, tokenizer_id, lora_rank

    """
    request = ModelIdRequest(model_id=training_run_id)
    return await _req(HttpMethod.POST, "/api/v1/get_info", body=request.model_dump())


training_tools = [
    create_lora_training,
    create_training_from_checkpoint,
    create_training_from_checkpoint_with_optimizer,
    training_forward,
    training_forward_backward,
    training_forward_backward_custom,
    training_optim_step,
    get_training_info,
]
