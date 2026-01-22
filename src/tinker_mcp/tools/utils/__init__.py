# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Utility tools for hyperparameters and model info."""

from .hyperparams import compute_lr_schedule, estimate_lora_params, get_recommended_lr
from .model_info import get_model_attributes, get_recommended_renderer, list_available_models


utils_tools = [
    # Hyperparameters
    get_recommended_lr,
    compute_lr_schedule,
    estimate_lora_params,
    # Model info
    get_recommended_renderer,
    get_model_attributes,
    list_available_models,
]

__all__ = [
    "compute_lr_schedule",
    "estimate_lora_params",
    "get_model_attributes",
    "get_recommended_lr",
    "get_recommended_renderer",
    "list_available_models",
    "utils_tools",
]
