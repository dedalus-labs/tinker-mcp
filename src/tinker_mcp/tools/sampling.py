# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Sampling and inference tools."""

from dedalus_mcp import tool
from dedalus_mcp.types import ToolAnnotations

from tinker_mcp.tinker_types import (
    DetokenizeResult,
    SamplerCreatedResult,
    SamplerFromTrainingResult,
    SamplingParams,
    TokenizeResult,
)

from ._common import TinkerError, TinkerResult, _call, _client


@tool(
    description="Create inference client. Use model_path for checkpoints or base_model for pretrained.",
    tags=["sampling", "session", "write", "inference", "start"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def create_sampling_client(model_path: str | None = None, base_model: str | None = None) -> TinkerResult:
    """Create a sampling client for text generation.

    Args:
        model_path: Path to saved sampler weights (tinker:// path)
        base_model: Base model identifier (alternative to model_path)

    Returns:
        TinkerResult with sampler_id

    """
    try:
        client = _client()
        sampler_id = await client.create_sampling_client(model_path=model_path, base_model=base_model)
        return TinkerResult(
            success=True,
            data=SamplerCreatedResult(sampler_id=sampler_id, model_path=model_path or "", base_model=base_model or ""),
        )
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Generate text. Use temperature=0 for deterministic. Set topk_prompt_logprobs for distillation.",
    tags=["sampling", "inference", "read", "generation", "completions"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def sample_text(
    sampler_id: str,
    prompt_tokens: list[int],
    num_samples: int = 1,
    max_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    stop: list[str] | None = None,
    include_prompt_logprobs: bool = False,
    topk_prompt_logprobs: int = 0,
) -> TinkerResult:
    """Generate text completions from a trained model.

    Args:
        sampler_id: Sampler session ID
        prompt_tokens: Input token IDs
        num_samples: Number of sequences to generate
        max_tokens: Maximum tokens per sequence
        temperature: Sampling temperature (higher = more random)
        top_p: Nucleus sampling threshold
        top_k: Top-k sampling (0 = disabled)
        seed: Random seed for reproducibility
        stop: Stop sequences to end generation
        include_prompt_logprobs: Include prompt token log probabilities
        topk_prompt_logprobs: Return top-k logprobs per prompt token (for distillation)

    Returns:
        TinkerResult with sequences and optional prompt_logprobs/topk_prompt_logprobs

    """
    params = SamplingParams(
        max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, stop=stop or []
    )
    return await _call(
        _client().sample,
        sampler_id=sampler_id,
        prompt_tokens=prompt_tokens,
        num_samples=num_samples,
        sampling_params=params,
        include_prompt_logprobs=include_prompt_logprobs,
        topk_prompt_logprobs=topk_prompt_logprobs,
    )


@tool(
    description="Compute logprobs for tokens. Use for perplexity/KL/importance-sampling in RL.",
    tags=["sampling", "inference", "read", "logprobs", "eval", "perplexity"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def compute_logprobs(sampler_id: str, prompt_tokens: list[int]) -> TinkerResult:
    """Compute log probabilities for each token in a prompt.

    Args:
        sampler_id: Sampler session ID
        prompt_tokens: Input token IDs

    Returns:
        TinkerResult with logprobs list

    """
    return await _call(_client().compute_logprobs, sampler_id=sampler_id, prompt_tokens=prompt_tokens)


@tool(
    description="Save weights + create sampler atomically. Use in RL loops for immediate policy sampling.",
    tags=["training", "sampling", "write", "rl", "checkpoint"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def save_and_create_sampler(training_run_id: str) -> TinkerResult:
    """Save current weights and create a sampler in one operation.

    More efficient than save_weights_for_sampling + create_sampling_client
    for RL workflows where you need to immediately sample from trained weights.

    Args:
        training_run_id: Training session ID

    Returns:
        TinkerResult with sampler_id

    """
    try:
        client = _client()
        sampler_id = await client.save_and_create_sampler(training_run_id)
        return TinkerResult(
            success=True, data=SamplerFromTrainingResult(sampler_id=sampler_id, training_run_id=training_run_id)
        )
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Tokenize text using a sampler's tokenizer",
    tags=["sampling", "tokenizer", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def sampler_tokenize(sampler_id: str, text: str, add_special_tokens: bool = True) -> TinkerResult:
    """Tokenize text using a sampler's tokenizer.

    Use this when you only have a sampling client (no training session).

    Args:
        sampler_id: Sampler session ID
        text: Text to tokenize
        add_special_tokens: Add BOS/EOS tokens (default: True)

    Returns:
        TinkerResult with tokens list and num_tokens

    """
    try:
        client = _client()
        tokens = await client.sampler_tokenize(sampler_id=sampler_id, text=text, add_special_tokens=add_special_tokens)
        return TinkerResult(success=True, data=TokenizeResult(tokens=tokens, num_tokens=len(tokens)))
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Decode token IDs back to text using a sampler's tokenizer",
    tags=["sampling", "tokenizer", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def sampler_decode(sampler_id: str, tokens: list[int]) -> TinkerResult:
    """Decode token IDs back to text using a sampler's tokenizer.

    Use this when you only have a sampling client (no training session).

    Args:
        sampler_id: Sampler session ID
        tokens: Token IDs to decode

    Returns:
        TinkerResult with decoded text

    """
    try:
        client = _client()
        text = await client.sampler_decode(sampler_id=sampler_id, tokens=tokens)
        return TinkerResult(success=True, data=DetokenizeResult(text=text))
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


sampling_tools = [
    create_sampling_client,
    sample_text,
    compute_logprobs,
    save_and_create_sampler,
    sampler_tokenize,
    sampler_decode,
]
