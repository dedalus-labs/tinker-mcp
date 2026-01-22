# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Hyperparameter calculation tools.

Learning rate selection, schedule computation, and LoRA capacity estimation.
"""

import math
from typing import Literal

from dedalus_mcp import tool
from dedalus_mcp.types import ToolAnnotations

from tinker_mcp.models import get_hidden_size
from tinker_mcp.tinker_types import LearningRateResult, LoraParamsResult, LRScheduleResult

from .._common import TinkerResult


@tool(
    description="Calculate optimal LR for model. LoRA needs ~10x higher than full fine-tuning.",
    tags=["hyperparameter", "training", "read", "lr", "lora", "guidance"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def get_recommended_lr(model_name: str, is_lora: bool = True) -> TinkerResult:
    """Calculate the recommended learning rate for a model.

    Uses the formula from Tinker docs:
    LR = base_lr * lora_multiplier * (2000 / hidden_size) ^ exponent

    Args:
        model_name: Model identifier (e.g., "meta-llama/Llama-3.1-8B")
        is_lora: Whether using LoRA (True) or full fine-tuning (False)

    Returns:
        TinkerResult with learning_rate and formula details

    """
    try:
        base_lr = 5e-5
        lora_multiplier = 10.0 if is_lora else 1.0

        model_lower = model_name.lower()
        if "llama" in model_lower:
            exponent = 0.781
        elif "qwen" in model_lower:
            exponent = 0.0775
        else:
            # Default to Qwen exponent for unknown models
            exponent = 0.0775

        hidden_size = get_hidden_size(model_name)
        lr = base_lr * lora_multiplier * (2000 / hidden_size) ** exponent

        return TinkerResult(
            success=True,
            data=LearningRateResult(
                learning_rate=lr,
                model_name=model_name,
                is_lora=is_lora,
                hidden_size=hidden_size,
                exponent=exponent,
                formula=f"{base_lr} * {lora_multiplier} * (2000/{hidden_size})^{exponent}",
            ),
        )
    except Exception as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Calculate LR decay multiplier. Cosine recommended. Multiply base LR by result.",
    tags=["hyperparameter", "training", "read", "schedule", "decay", "warmup"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def compute_lr_schedule(
    schedule: Literal["linear", "cosine", "constant"], step: int, total_steps: int
) -> TinkerResult:
    """Compute the learning rate multiplier for a given step.

    Args:
        schedule: LR schedule type (linear, cosine, constant)
        step: Current training step
        total_steps: Total number of training steps

    Returns:
        TinkerResult with multiplier and effective_lr formula

    """
    if step < 0 or total_steps <= 0:
        return TinkerResult(success=False, error="Invalid step or total_steps")

    progress = step / total_steps
    if schedule == "linear":
        multiplier = 1 - progress
    elif schedule == "cosine":
        multiplier = 0.5 * (1 + math.cos(math.pi * progress))
    elif schedule == "constant":
        multiplier = 1.0
    else:
        return TinkerResult(success=False, error=f"Unknown schedule: {schedule}")

    return TinkerResult(
        success=True,
        data=LRScheduleResult(
            schedule=schedule,
            step=step,
            total_steps=total_steps,
            progress=progress,
            multiplier=multiplier,
            formula="effective_lr = base_lr * multiplier",
        ),
    )


@tool(
    description="Estimate LoRA params. SL: params >= completion tokens. RL: rank 32 usually enough.",
    tags=["hyperparameter", "training", "read", "lora", "rank", "capacity"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def estimate_lora_params(model_name: str, lora_rank: int = 32) -> TinkerResult:
    """Estimate LoRA parameter count for capacity planning.

    LoRA performs well when param count >= completion token count in dataset.
    For RL, even small ranks work well.

    Args:
        model_name: Model identifier
        lora_rank: LoRA rank (default: 32)

    Returns:
        TinkerResult with estimated param count and guidance

    """
    try:
        hidden_size = get_hidden_size(model_name)

        # Rough estimation: 2 * hidden_size * num_layers * lora_rank
        # Most models have hidden_size/128 layers approximately
        estimated_layers = max(hidden_size // 128, 24)
        # Each layer has ~8 LoRA-able matrices (q,k,v,o,gate,up,down + sometimes more)
        matrices_per_layer = 8
        params_per_matrix = 2 * hidden_size * lora_rank  # A and B matrices

        total_params = estimated_layers * matrices_per_layer * params_per_matrix

        return TinkerResult(
            success=True,
            data=LoraParamsResult(
                model_name=model_name,
                lora_rank=lora_rank,
                estimated_params=total_params,
                estimated_params_millions=total_params / 1e6,
                guidance=(
                    f"For SL: dataset completion tokens should be <= {total_params:,}. "
                    f"For RL: rank {lora_rank} is typically sufficient regardless of dataset size."
                ),
            ),
        )
    except Exception as e:
        return TinkerResult(success=False, error=str(e))
