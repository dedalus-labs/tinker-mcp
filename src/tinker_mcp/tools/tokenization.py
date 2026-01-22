# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tokenization and data preparation tools."""

from dedalus_mcp import tool
from dedalus_mcp.types import ToolAnnotations

from tinker_mcp.tinker_types import DetokenizeResult, TokenizeResult

from ._common import TinkerError, TinkerResult, _client


@tool(
    description="Tokenize text into token IDs using the model's tokenizer",
    tags=["tokenizer", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def tokenize(training_run_id: str, text: str, add_special_tokens: bool = True) -> TinkerResult:
    """Convert text to token IDs.

    Args:
        training_run_id: Training session ID
        text: Text to tokenize
        add_special_tokens: Add BOS/EOS tokens (default: True)

    Returns:
        TinkerResult with tokens list and num_tokens

    """
    try:
        client = _client()
        tokens = await client.tokenize(
            training_run_id=training_run_id, text=text, add_special_tokens=add_special_tokens
        )
        return TinkerResult(success=True, data=TokenizeResult(tokens=tokens, num_tokens=len(tokens)))
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Decode token IDs back to text",
    tags=["tokenizer", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def decode(training_run_id: str, tokens: list[int]) -> TinkerResult:
    """Convert token IDs back to text.

    Args:
        training_run_id: Training session ID
        tokens: Token IDs to decode

    Returns:
        TinkerResult with decoded text

    """
    try:
        client = _client()
        text = await client.decode(training_run_id=training_run_id, tokens=tokens)
        return TinkerResult(success=True, data=DetokenizeResult(text=text))
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Prepare a training example from prompt and completion text",
    tags=["data", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def prepare_training_example(training_run_id: str, prompt: str, completion: str) -> TinkerResult:
    """Convert prompt/completion text pair into training data format.

    Args:
        training_run_id: Training session ID
        prompt: Input text (what the model sees)
        completion: Desired output (what the model should learn)

    Returns:
        TinkerResult with training example ready for forward_backward

    """
    try:
        client = _client()
        example = await client.prepare_training_example(
            training_run_id=training_run_id, prompt=prompt, completion=completion
        )
        return TinkerResult(success=True, data=example)
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Prepare a training example for RL (PPO, CISPO, DRO)",
    tags=["data", "rl", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def prepare_rl_example(
    training_run_id: str,
    prompt: str,
    completion: str,
    reward: float,
    old_logprobs: list[float] | None = None,
    baseline: float = 0.0,
) -> TinkerResult:
    """Prepare training data for reinforcement learning.

    Use this for PPO, CISPO, DRO, or importance_sampling loss functions.

    Args:
        training_run_id: Training session ID
        prompt: The input prompt
        completion: The generated completion (from sampling)
        reward: Reward score (higher = better)
        old_logprobs: Log probs from when completion was sampled
        baseline: Baseline to subtract from reward (default: 0.0)

    Returns:
        TinkerResult with RL training example

    """
    try:
        client = _client()
        example = await client.prepare_rl_example(
            training_run_id=training_run_id,
            prompt=prompt,
            completion=completion,
            reward=reward,
            old_logprobs=old_logprobs,
            baseline=baseline,
        )
        return TinkerResult(success=True, data=example)
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


tokenization_tools = [tokenize, decode, prepare_training_example, prepare_rl_example]
