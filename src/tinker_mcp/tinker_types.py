# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Pydantic models for Tinker MCP.

Re-exports SDK types for parameters, defines HTTP request bodies for DAuth dispatch.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# Re-export SDK parameter types (don't duplicate)
from tinker.types import AdamParams as AdamParams
from tinker.types import LoraConfig as LoraConfig
from tinker.types import ModelInput as ModelInput
from tinker.types import SamplingParams as SamplingParams


# --- Enums ---


class LossFunction(str, Enum):
    """Built-in loss functions supported by Tinker."""

    CROSS_ENTROPY = "cross_entropy"
    IMPORTANCE_SAMPLING = "importance_sampling"
    PPO = "ppo"
    CISPO = "cispo"
    DRO = "dro"


class CheckpointType(str, Enum):
    """Types of checkpoints in Tinker."""

    TRAINING = "training"
    SAMPLER = "sampler"


# --- Loss Config Types ---


class PPOConfig(BaseModel):
    """Configuration for PPO loss function."""

    clip_low_threshold: float = Field(default=0.2, description="Lower clipping threshold for policy ratio")
    clip_high_threshold: float = Field(default=0.2, description="Upper clipping threshold for policy ratio")


class CISPOConfig(BaseModel):
    """Configuration for CISPO loss function."""

    clip_low_threshold: float = Field(default=0.2, description="Lower clipping threshold")
    clip_high_threshold: float = Field(default=0.2, description="Upper clipping threshold")


class DROConfig(BaseModel):
    """Configuration for DRO loss function."""

    beta: float = Field(default=0.1, description="Beta parameter for quadratic penalty", gt=0.0)


# --- HTTP Request Body Models ---
# Simplified bodies for DAuth dispatch (no SDK session fields like seq_id, type)


class CreateModelRequest(BaseModel):
    """Request body for creating a new model/training session."""

    base_model: str | None = Field(default=None, description="Base model identifier")
    model_path: str | None = Field(default=None, description="Path to checkpoint to load from")
    load_optimizer: bool = Field(default=False, description="Whether to load optimizer state")
    lora_config: LoraConfig | None = Field(default=None, description="LoRA configuration")
    user_metadata: dict[str, Any] | None = Field(default=None, description="User-provided metadata")


class ForwardBackwardRequest(BaseModel):
    """Request body for forward/forward-backward pass (same fields)."""

    model_id: str = Field(description="Training session ID")
    data: list[dict[str, Any]] = Field(description="Training examples")
    loss_fn: str = Field(default="cross_entropy", description="Loss function name")
    loss_config: dict[str, Any] | None = Field(default=None, description="Loss-specific configuration")


# Alias for clarity in forward-only case
ForwardRequest = ForwardBackwardRequest


class ForwardBackwardCustomRequest(BaseModel):
    """Request body for custom loss forward-backward pass."""

    model_id: str = Field(description="Training session ID")
    data: list[dict[str, Any]] = Field(description="Training examples")
    loss_fn_code: str = Field(description="Python code defining loss_fn function")


class OptimStepRequest(BaseModel):
    """Request body for optimization step."""

    model_id: str = Field(description="Training session ID")
    adam_params: AdamParams = Field(default_factory=AdamParams, description="Adam optimizer parameters")


class ModelIdRequest(BaseModel):
    """Request body with just model_id (get_info, save_and_create_sampler)."""

    model_id: str = Field(description="Training session ID")


class SaveWeightsRequest(BaseModel):
    """Request body for saving weights (both full and sampler-optimized)."""

    model_id: str = Field(description="Training session ID")
    path: str = Field(description="Checkpoint name/path")


class LoadWeightsRequest(BaseModel):
    """Request body for loading weights."""

    model_id: str = Field(description="Training session ID")
    path: str = Field(description="Tinker path to load from")
    load_optimizer: bool = Field(default=False, description="Whether to load optimizer state")


class CreateSamplingSessionRequest(BaseModel):
    """Request body for creating a sampling session."""

    model_path: str | None = Field(default=None, description="Path to sampler weights")
    base_model: str | None = Field(default=None, description="Base model identifier")


class SampleRequest(BaseModel):
    """Request body for text generation."""

    sampling_session_id: str = Field(description="Sampler session ID")
    prompt: ModelInput = Field(description="Input prompt tokens")
    num_samples: int = Field(default=1, description="Number of sequences to generate")
    sampling_params: SamplingParams = Field(default_factory=SamplingParams, description="Sampling parameters")
    include_prompt_logprobs: bool = Field(default=False, description="Include prompt logprobs")
    topk_prompt_logprobs: int = Field(default=0, description="Top-k prompt logprobs")


class ComputeLogprobsRequest(BaseModel):
    """Request body for computing logprobs."""

    sampling_session_id: str = Field(description="Sampler session ID")
    prompt: ModelInput = Field(description="Input tokens")


class TokenizeRequest(BaseModel):
    """Request body for tokenization."""

    model_id: str | None = Field(default=None, description="Training session ID")
    sampling_session_id: str | None = Field(default=None, description="Sampler session ID")
    text: str = Field(description="Text to tokenize")
    add_special_tokens: bool = Field(default=True, description="Add BOS/EOS tokens")


class DecodeRequest(BaseModel):
    """Request body for decoding tokens."""

    model_id: str | None = Field(default=None, description="Training session ID")
    sampling_session_id: str | None = Field(default=None, description="Sampler session ID")
    tokens: list[int] = Field(description="Token IDs to decode")


class PrepareTrainingExampleRequest(BaseModel):
    """Request body for preparing a training example."""

    model_id: str = Field(description="Training session ID")
    prompt: str = Field(description="Input text")
    completion: str = Field(description="Target completion")


class PrepareRLExampleRequest(BaseModel):
    """Request body for preparing an RL training example."""

    model_id: str = Field(description="Training session ID")
    prompt: str = Field(description="Input prompt")
    completion: str = Field(description="Generated completion")
    reward: float = Field(description="Reward score")
    old_logprobs: list[float] | None = Field(default=None, description="Old policy logprobs")
    baseline: float = Field(default=0.0, description="Baseline for advantage")


# --- Response Models ---


class ServerCapabilities(BaseModel):
    """Response from get_server_capabilities."""

    models: list[str] = Field(default_factory=list, description="List of supported base models")
    features: dict[str, Any] = Field(default_factory=dict, description="Server feature flags and capabilities")
    limits: dict[str, Any] = Field(default_factory=dict, description="Operational limits (batch sizes, etc.)")


class TrainingRunInfo(BaseModel):
    """Information about a training run."""

    training_run_id: str = Field(description="Unique training run identifier")
    base_model: str = Field(description="Base model identifier")
    is_lora: bool = Field(description="Whether LoRA is enabled")
    lora_rank: int | None = Field(default=None, description="LoRA rank if enabled")
    created_at: str | None = Field(default=None, description="Creation timestamp")
    user_metadata: dict[str, Any] | None = Field(default=None, description="User-provided metadata")


class CheckpointInfo(BaseModel):
    """Information about a saved checkpoint."""

    checkpoint_id: str = Field(description="Unique checkpoint identifier")
    checkpoint_type: CheckpointType = Field(description="Type of checkpoint")
    tinker_path: str = Field(description="Full Tinker path to checkpoint")
    created_at: str = Field(description="Creation timestamp")
    size_bytes: int | None = Field(default=None, description="Checkpoint size")
    is_public: bool = Field(default=False, description="Whether publicly accessible")


class ForwardResult(BaseModel):
    """Result from forward pass."""

    loss_sum: float = Field(description="Sum of losses")
    metrics: dict[str, float] = Field(default_factory=dict, description="Additional metrics from loss computation")


class ForwardBackwardResult(BaseModel):
    """Result from forward_backward pass."""

    loss_sum: float = Field(description="Sum of losses")
    logprobs: list[float] = Field(default_factory=list, description="Log probabilities for each token")
    metrics: dict[str, float] = Field(default_factory=dict, description="Additional metrics from loss computation")


class OptimStepResult(BaseModel):
    """Result from optimization step."""

    metrics: dict[str, float] = Field(default_factory=dict, description="Optimization step metrics (grad_norm, etc.)")


class SaveWeightsResult(BaseModel):
    """Result from save_state or save_weights_for_sampler."""

    path: str = Field(description="Tinker path to saved weights")
    checkpoint_id: str | None = Field(default=None, description="Checkpoint identifier")


class LoadWeightsResult(BaseModel):
    """Result from load_state."""

    success: bool = Field(description="Whether load succeeded")
    message: str | None = Field(default=None, description="Status message")


class SampledSequence(BaseModel):
    """A single generated sequence."""

    token_ids: list[int] = Field(description="Generated token IDs")
    text: str | None = Field(default=None, description="Decoded text if available")
    stop_reason: str | None = Field(default=None, description="Why generation stopped (length, stop_token, etc.)")
    logprobs: list[float] | None = Field(default=None, description="Log probabilities if requested")


class SampleResult(BaseModel):
    """Result from sampling."""

    sequences: list[SampledSequence] = Field(description="Generated sequences")
    prompt_logprobs: list[float] | None = Field(default=None, description="Prompt token logprobs if requested")


class ComputeLogprobsResult(BaseModel):
    """Result from compute_logprobs."""

    logprobs: list[float | None] = Field(description="Log probabilities per token (None for uncomputable positions)")


class CheckpointArchiveUrl(BaseModel):
    """Response with signed download URL."""

    url: str = Field(description="Signed URL for downloading checkpoint archive")
    expires_at: str = Field(description="URL expiration timestamp")


class SessionInfo(BaseModel):
    """Information about a Tinker session."""

    session_id: str = Field(description="Unique session identifier")
    training_run_ids: list[str] = Field(default_factory=list, description="Associated training runs")
    sampler_ids: list[str] = Field(default_factory=list, description="Associated sampler sessions")
    created_at: str | None = Field(default=None, description="Creation timestamp")


class SamplerInfo(BaseModel):
    """Information about a sampler."""

    sampler_id: str = Field(description="Unique sampler identifier")
    base_model: str = Field(description="Base model identifier")
    model_path: str | None = Field(default=None, description="Path to model weights")


class HealthStatus(BaseModel):
    """Server health status."""

    status: str = Field(description="Health status (ok, degraded, unhealthy)")
    message: str | None = Field(default=None, description="Status message")


class WeightsInfo(BaseModel):
    """Information about saved weights from a tinker path."""

    base_model: str = Field(description="Base model identifier")
    is_lora: bool = Field(description="Whether this is a LoRA checkpoint")
    lora_rank: int | None = Field(default=None, description="LoRA rank if applicable")
    train_mlp: bool | None = Field(default=None, description="Whether MLP layers were trained")
    train_attn: bool | None = Field(default=None, description="Whether attention layers were trained")
    train_unembed: bool | None = Field(default=None, description="Whether unembed layer was trained")


class ModelInfo(BaseModel):
    """Model architecture information."""

    arch: str = Field(description="Model architecture name")
    model_name: str = Field(description="Full model name")
    tokenizer_id: str = Field(description="Tokenizer identifier")
    lora_rank: int | None = Field(default=None, description="LoRA rank if applicable")


# --- Paginated Response Models ---


class PaginatedTrainingRuns(BaseModel):
    """Paginated list of training runs."""

    training_runs: list[TrainingRunInfo] = Field(description="Training runs")
    total: int = Field(description="Total number of runs")
    next_cursor: str | None = Field(default=None, description="Cursor for next page")


class PaginatedCheckpoints(BaseModel):
    """Paginated list of checkpoints."""

    checkpoints: list[CheckpointInfo] = Field(description="Checkpoints")
    total: int = Field(description="Total number of checkpoints")
    next_cursor: str | None = Field(default=None, description="Cursor for next page")


class PaginatedSessions(BaseModel):
    """Paginated list of sessions."""

    sessions: list[SessionInfo] = Field(description="Sessions")
    total: int = Field(description="Total number of sessions")
    next_cursor: str | None = Field(default=None, description="Cursor for next page")


# --- Tool Result Types ---


class LearningRateResult(BaseModel):
    """Result from get_recommended_lr."""

    learning_rate: float = Field(description="Computed learning rate")
    model_name: str = Field(description="Model identifier")
    is_lora: bool = Field(description="Whether LoRA is enabled")
    hidden_size: int = Field(description="Model hidden dimension size")
    exponent: float = Field(description="Scaling exponent used")
    formula: str = Field(description="Formula used for computation")


class RendererResult(BaseModel):
    """Result from get_recommended_renderer."""

    model_name: str = Field(description="Model identifier")
    recommended: str = Field(description="Recommended renderer/chat template")
    alternatives: list[str] = Field(default_factory=list, description="Alternative renderers")
    note: str = Field(description="Usage guidance")


class LRScheduleResult(BaseModel):
    """Result from compute_lr_schedule."""

    schedule: str = Field(description="Schedule type used")
    step: int = Field(description="Current step")
    total_steps: int = Field(description="Total training steps")
    progress: float = Field(description="Training progress (0-1)")
    multiplier: float = Field(description="LR multiplier at current step")
    formula: str = Field(description="How to apply the multiplier")


class ModelAttributesResult(BaseModel):
    """Result from get_model_attributes."""

    model_name: str = Field(description="Model identifier")
    organization: str = Field(description="Model organization/author")
    size: str = Field(description="Model size (e.g., '8B', '70B')")
    is_chat: bool = Field(description="Whether this is a chat/instruct model")
    is_base: bool = Field(description="Whether this is a base model")
    is_vl: bool = Field(description="Whether this is a vision-language model")
    is_moe: bool = Field(description="Whether this is a mixture-of-experts model")
    recommended_renderer: str = Field(description="Recommended chat template")


class LoraParamsResult(BaseModel):
    """Result from estimate_lora_params."""

    model_name: str = Field(description="Model identifier")
    lora_rank: int = Field(description="LoRA rank used")
    estimated_params: int = Field(description="Estimated total LoRA parameters")
    estimated_params_millions: float = Field(description="Estimated params in millions")
    guidance: str = Field(description="Capacity planning guidance")


class TrainingCreatedResult(BaseModel):
    """Result from create_lora_training."""

    training_run_id: str = Field(description="Created training run ID")
    base_model: str = Field(description="Base model used")
    lora_rank: int = Field(description="LoRA rank configured")


class TrainingLoadedResult(BaseModel):
    """Result from load_training_state."""

    training_run_id: str = Field(description="Training run ID")
    loaded_from: str = Field(description="Tinker path weights were loaded from")


class TrainingResumedResult(BaseModel):
    """Result from resume_training."""

    training_run_id: str = Field(description="Training run ID")
    loaded_from: str = Field(description="Tinker path weights were loaded from")
    optimizer_restored: bool = Field(description="Whether optimizer state was restored")


class SamplerCreatedResult(BaseModel):
    """Result from create_sampler."""

    sampler_id: str = Field(description="Created sampler ID")
    model_path: str = Field(description="Path to model weights")
    base_model: str = Field(description="Base model used")


class SamplerFromTrainingResult(BaseModel):
    """Result from create_sampler_from_training."""

    sampler_id: str = Field(description="Created sampler ID")
    training_run_id: str = Field(description="Training run ID weights came from")


class TokenizeResult(BaseModel):
    """Result from tokenize."""

    tokens: list[int] = Field(description="Token IDs")
    num_tokens: int = Field(description="Number of tokens")


class DetokenizeResult(BaseModel):
    """Result from detokenize."""

    text: str = Field(description="Decoded text")


class CheckpointActionResult(BaseModel):
    """Result from checkpoint actions (delete, publish, unpublish)."""

    action: str = Field(description="Action performed (deleted, published, unpublished)")
    target: str = Field(description="Checkpoint ID or Tinker path affected")
