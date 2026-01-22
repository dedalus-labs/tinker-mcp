# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tinker model registry and specifications.

Contains metadata for all supported models including architecture, training type,
hidden sizes, and recommended renderers.

Reference: https://tinker-docs.thinkingmachines.ai/
"""

from collections.abc import Iterator
from enum import Enum

from pydantic import BaseModel, Field


# --- Enums ---


class TrainingType(str, Enum):
    """Model training type determines behavior and use case.

    - BASE: Foundation models for research or custom post-training
    - INSTRUCTION: Fast inference, follows instructions directly
    - REASONING: Always uses chain-of-thought before visible output
    - HYBRID: Can toggle thinking mode via renderer/argument
    - VISION: Vision-language models that process images + text
    """

    BASE = "base"
    INSTRUCTION = "instruction"
    REASONING = "reasoning"
    HYBRID = "hybrid"
    VISION = "vision"


class Architecture(str, Enum):
    """Model architecture affects cost and performance.

    - DENSE: Standard transformer, all parameters active
    - MOE: Mixture of Experts, sparse activation (more cost effective)
    """

    DENSE = "dense"
    MOE = "moe"


class ModelSize(str, Enum):
    """Model size category.

    - COMPACT: 1B-4B parameters
    - SMALL: 8B parameters
    - MEDIUM: 30B-32B parameters
    - LARGE: 70B+ parameters
    """

    COMPACT = "compact"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


# --- Model Spec ---


class ModelSpec(BaseModel):
    """Full specification for a Tinker-supported model."""

    name: str = Field(description="Full model identifier (org/model)")
    training_type: TrainingType = Field(description="Training/fine-tuning type")
    architecture: Architecture = Field(description="Dense or MoE")
    size: ModelSize = Field(description="Model size category")
    hidden_size: int = Field(description="Hidden dimension (for LR calculation)")
    renderers: list[str] = Field(default_factory=list, description="Supported renderers, first is recommended")

    @property
    def organization(self) -> str:
        """Extract organization from model name."""
        return self.name.split("/")[0] if "/" in self.name else "unknown"

    @property
    def recommended_renderer(self) -> str:
        """Get the recommended renderer (first in list or default)."""
        return self.renderers[0] if self.renderers else "role_colon"


# --- Model Registry ---


class ModelRegistry:
    """Registry of all Tinker-supported models.

    Supports iteration, lookup by name, and filtering.

    Usage:
        for model in MODELS:
            print(model.name)

        spec = MODELS["Qwen/Qwen3-8B"]
        moe_models = MODELS.filter(architecture=Architecture.MOE)
    """

    def __init__(self, models: list[ModelSpec]) -> None:
        self._models = {m.name: m for m in models}
        self._list = models

    def __getitem__(self, name: str) -> ModelSpec:
        """Get model by name."""
        return self._models[name]

    def __contains__(self, name: str) -> bool:
        """Check if model exists."""
        return name in self._models

    def __iter__(self) -> Iterator[ModelSpec]:
        """Iterate over all models."""
        return iter(self._list)

    def __len__(self) -> int:
        """Number of models."""
        return len(self._list)

    def get(self, name: str) -> ModelSpec | None:
        """Get model by name, returns None if not found."""
        return self._models.get(name)

    def filter(
        self,
        training_type: TrainingType | None = None,
        architecture: Architecture | None = None,
        size: ModelSize | None = None,
    ) -> list[ModelSpec]:
        """Filter models by criteria."""
        result = list(self._list)
        if training_type:
            result = [m for m in result if m.training_type == training_type]
        if architecture:
            result = [m for m in result if m.architecture == architecture]
        if size:
            result = [m for m in result if m.size == size]
        return result

    @property
    def names(self) -> list[str]:
        """List all model names."""
        return list(self._models.keys())


# --- Model Definitions ---

_MODELS = [
    # --- Qwen Vision ---
    ModelSpec(
        name="Qwen/Qwen3-VL-235B-A22B-Instruct",
        training_type=TrainingType.VISION,
        architecture=Architecture.MOE,
        size=ModelSize.LARGE,
        hidden_size=4096,
        renderers=["qwen3_vl_instruct"],
    ),
    ModelSpec(
        name="Qwen/Qwen3-VL-30B-A3B-Instruct",
        training_type=TrainingType.VISION,
        architecture=Architecture.MOE,
        size=ModelSize.MEDIUM,
        hidden_size=2048,
        renderers=["qwen3_vl_instruct"],
    ),
    # --- Qwen Instruction ---
    ModelSpec(
        name="Qwen/Qwen3-235B-A22B-Instruct-2507",
        training_type=TrainingType.INSTRUCTION,
        architecture=Architecture.MOE,
        size=ModelSize.LARGE,
        hidden_size=4096,
        renderers=["qwen3_instruct"],
    ),
    ModelSpec(
        name="Qwen/Qwen3-30B-A3B-Instruct-2507",
        training_type=TrainingType.INSTRUCTION,
        architecture=Architecture.MOE,
        size=ModelSize.MEDIUM,
        hidden_size=2048,
        renderers=["qwen3_instruct"],
    ),
    ModelSpec(
        name="Qwen/Qwen3-4B-Instruct-2507",
        training_type=TrainingType.INSTRUCTION,
        architecture=Architecture.DENSE,
        size=ModelSize.COMPACT,
        hidden_size=2560,
        renderers=["qwen3_instruct"],
    ),
    # --- Qwen Hybrid ---
    ModelSpec(
        name="Qwen/Qwen3-30B-A3B",
        training_type=TrainingType.HYBRID,
        architecture=Architecture.MOE,
        size=ModelSize.MEDIUM,
        hidden_size=2048,
        renderers=["qwen3", "qwen3_disable_thinking"],
    ),
    ModelSpec(
        name="Qwen/Qwen3-32B",
        training_type=TrainingType.HYBRID,
        architecture=Architecture.DENSE,
        size=ModelSize.MEDIUM,
        hidden_size=5120,
        renderers=["qwen3", "qwen3_disable_thinking"],
    ),
    ModelSpec(
        name="Qwen/Qwen3-8B",
        training_type=TrainingType.HYBRID,
        architecture=Architecture.DENSE,
        size=ModelSize.SMALL,
        hidden_size=4096,
        renderers=["qwen3", "qwen3_disable_thinking"],
    ),
    # --- Qwen Base ---
    ModelSpec(
        name="Qwen/Qwen3-30B-A3B-Base",
        training_type=TrainingType.BASE,
        architecture=Architecture.MOE,
        size=ModelSize.MEDIUM,
        hidden_size=2048,
        renderers=["role_colon"],
    ),
    ModelSpec(
        name="Qwen/Qwen3-8B-Base",
        training_type=TrainingType.BASE,
        architecture=Architecture.DENSE,
        size=ModelSize.SMALL,
        hidden_size=4096,
        renderers=["role_colon"],
    ),
    # --- OpenAI OSS (Reasoning) ---
    ModelSpec(
        name="openai/gpt-oss-120b",
        training_type=TrainingType.REASONING,
        architecture=Architecture.MOE,
        size=ModelSize.MEDIUM,
        hidden_size=2880,
        renderers=["gpt_oss_no_sysprompt", "gpt_oss_medium_reasoning"],
    ),
    ModelSpec(
        name="openai/gpt-oss-20b",
        training_type=TrainingType.REASONING,
        architecture=Architecture.MOE,
        size=ModelSize.SMALL,
        hidden_size=2880,
        renderers=["gpt_oss_no_sysprompt", "gpt_oss_medium_reasoning"],
    ),
    # --- DeepSeek ---
    ModelSpec(
        name="deepseek-ai/DeepSeek-V3.1",
        training_type=TrainingType.HYBRID,
        architecture=Architecture.MOE,
        size=ModelSize.LARGE,
        hidden_size=7168,
        renderers=["deepseekv3", "deepseekv3_thinking"],
    ),
    ModelSpec(
        name="deepseek-ai/DeepSeek-V3.1-Base",
        training_type=TrainingType.BASE,
        architecture=Architecture.MOE,
        size=ModelSize.LARGE,
        hidden_size=7168,
        renderers=["role_colon"],
    ),
    # --- Meta Llama ---
    ModelSpec(
        name="meta-llama/Llama-3.1-70B",
        training_type=TrainingType.BASE,
        architecture=Architecture.DENSE,
        size=ModelSize.LARGE,
        hidden_size=8192,
        renderers=["role_colon"],
    ),
    ModelSpec(
        name="meta-llama/Llama-3.3-70B-Instruct",
        training_type=TrainingType.INSTRUCTION,
        architecture=Architecture.DENSE,
        size=ModelSize.LARGE,
        hidden_size=8192,
        renderers=["llama3"],
    ),
    ModelSpec(
        name="meta-llama/Llama-3.1-8B",
        training_type=TrainingType.BASE,
        architecture=Architecture.DENSE,
        size=ModelSize.SMALL,
        hidden_size=4096,
        renderers=["role_colon"],
    ),
    ModelSpec(
        name="meta-llama/Llama-3.1-8B-Instruct",
        training_type=TrainingType.INSTRUCTION,
        architecture=Architecture.DENSE,
        size=ModelSize.SMALL,
        hidden_size=4096,
        renderers=["llama3"],
    ),
    ModelSpec(
        name="meta-llama/Llama-3.2-3B",
        training_type=TrainingType.BASE,
        architecture=Architecture.DENSE,
        size=ModelSize.COMPACT,
        hidden_size=3072,
        renderers=["role_colon"],
    ),
    ModelSpec(
        name="meta-llama/Llama-3.2-3B-Instruct",
        training_type=TrainingType.INSTRUCTION,
        architecture=Architecture.DENSE,
        size=ModelSize.COMPACT,
        hidden_size=3072,
        renderers=["llama3"],
    ),
    ModelSpec(
        name="meta-llama/Llama-3.2-1B",
        training_type=TrainingType.BASE,
        architecture=Architecture.DENSE,
        size=ModelSize.COMPACT,
        hidden_size=2048,
        renderers=["role_colon"],
    ),
    ModelSpec(
        name="meta-llama/Llama-3.2-1B-Instruct",
        training_type=TrainingType.INSTRUCTION,
        architecture=Architecture.DENSE,
        size=ModelSize.COMPACT,
        hidden_size=2048,
        renderers=["llama3"],
    ),
    # --- Moonshot ---
    ModelSpec(
        name="moonshotai/Kimi-K2-Thinking",
        training_type=TrainingType.REASONING,
        architecture=Architecture.MOE,
        size=ModelSize.LARGE,
        hidden_size=7168,
        renderers=["kimi_k2"],
    ),
]

# Singleton registry instance
MODELS = ModelRegistry(_MODELS)


# --- Convenience functions ---


def get_model(name: str) -> ModelSpec | None:
    """Get model spec by name, returns None if not found."""
    return MODELS.get(name)


def get_hidden_size(model_name: str) -> int:
    """Get hidden size for a model.

    Raises ValueError if model not in registry.
    """
    spec = MODELS.get(model_name)
    if spec:
        return spec.hidden_size
    raise ValueError(f"Unknown model: {model_name}. Use MODELS.names to see supported models.")


def get_renderers(model_name: str) -> list[str]:
    """Get renderers for a model, first is recommended."""
    spec = MODELS.get(model_name)
    if spec:
        return spec.renderers
    return ["role_colon"]


def list_models(
    training_type: TrainingType | None = None, architecture: Architecture | None = None, size: ModelSize | None = None
) -> list[ModelSpec]:
    """List models with optional filtering."""
    return MODELS.filter(training_type=training_type, architecture=architecture, size=size)
