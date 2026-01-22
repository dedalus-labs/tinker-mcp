# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Fixtures for tool unit tests."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture
def mock_client():
    """Comprehensive mock TinkerClient for tool tests."""
    mock = MagicMock()

    # Server
    mock.get_server_capabilities = AsyncMock(return_value=MagicMock(models=["Qwen/Qwen3-8B"], features={}, limits={}))
    mock.health_check = AsyncMock(return_value=MagicMock(status="ok", message="Server responding"))

    # Training creation
    mock.create_lora_training_client = AsyncMock(return_value="run-123")
    mock.create_training_client_from_state = AsyncMock(return_value="run-456")
    mock.create_training_client_from_state_with_optimizer = AsyncMock(return_value="run-789")

    # Training operations
    mock.forward = AsyncMock(return_value=MagicMock(loss_sum=1.5, metrics={"loss:sum": 1.5}))
    mock.forward_backward = AsyncMock(return_value=MagicMock(loss_sum=1.5, logprobs=[], metrics={"loss:sum": 1.5}))
    mock.forward_backward_custom = AsyncMock(
        return_value=MagicMock(loss_sum=1.5, logprobs=[], metrics={"custom_loss": 1.5})
    )
    mock.optim_step = AsyncMock(return_value=MagicMock(metrics={"grad_norm": 0.5}))
    mock.get_training_info = AsyncMock(
        return_value=MagicMock(
            arch="transformer", model_name="Qwen/Qwen3-8B", tokenizer_id="Qwen/Qwen3-8B", lora_rank=32
        )
    )

    # Tokenization
    mock.tokenize = AsyncMock(return_value=[1, 2, 3, 4, 5])
    mock.decode = AsyncMock(return_value="Hello world")
    mock.prepare_training_example = AsyncMock(
        return_value={"model_input": {"tokens": [1, 2, 3]}, "loss_fn_inputs": {"target_tokens": [2, 3, 4]}}
    )
    mock.prepare_rl_example = AsyncMock(
        return_value={
            "model_input": {"tokens": [1, 2, 3]},
            "loss_fn_inputs": {"target_tokens": [2, 3, 4], "advantages": [0.5]},
        }
    )

    # State
    mock.save_state = AsyncMock(return_value=MagicMock(path="tinker://run-123/weights/000", checkpoint_id="ckpt-001"))
    mock.save_weights_for_sampler = AsyncMock(
        return_value=MagicMock(path="tinker://run-123/sampler/000", checkpoint_id="ckpt-002")
    )
    mock.load_state = AsyncMock(return_value=MagicMock(success=True, message="Weights loaded"))
    mock.load_state_with_optimizer = AsyncMock(return_value=MagicMock(success=True, message="Weights and optimizer loaded"))

    # Sampling
    mock.create_sampling_client = AsyncMock(return_value="sampler-123")
    mock.sample = AsyncMock(
        return_value=MagicMock(
            sequences=[MagicMock(token_ids=[6, 7, 8], text="generated", stop_reason="length", logprobs=[-0.5])],
            prompt_logprobs=[-0.1, -0.2],
        )
    )
    mock.compute_logprobs = AsyncMock(return_value=MagicMock(logprobs=[-0.1, -0.2, -0.3]))
    mock.save_and_create_sampler = AsyncMock(return_value="sampler-456")
    mock.sampler_tokenize = AsyncMock(return_value=[1, 2, 3])
    mock.sampler_decode = AsyncMock(return_value="Decoded text")

    # Sessions
    mock.list_training_runs = AsyncMock(
        return_value=MagicMock(
            training_runs=[MagicMock(training_run_id="run-123", base_model="Qwen/Qwen3-8B")], total=1
        )
    )
    mock.get_training_run = AsyncMock(
        return_value=MagicMock(training_run_id="run-123", base_model="Qwen/Qwen3-8B", is_lora=True, lora_rank=32)
    )
    mock.get_training_run_by_tinker_path = AsyncMock(
        return_value=MagicMock(training_run_id="run-123", base_model="Qwen/Qwen3-8B")
    )
    mock.list_sessions = AsyncMock(return_value=MagicMock(sessions=["sess-123"], total=1))
    mock.get_session = AsyncMock(
        return_value=MagicMock(session_id="sess-123", training_run_ids=["run-123"], sampler_ids=["sampler-123"])
    )
    mock.get_sampler = AsyncMock(return_value=MagicMock(sampler_id="sampler-123", base_model="Qwen/Qwen3-8B"))

    # Checkpoints
    mock.list_checkpoints = AsyncMock(
        return_value=MagicMock(
            checkpoints=[MagicMock(checkpoint_id="ckpt-001", tinker_path="tinker://run-123/weights/000")], total=1
        )
    )
    mock.list_user_checkpoints = AsyncMock(
        return_value=MagicMock(checkpoints=[MagicMock(checkpoint_id="ckpt-001")], total=1)
    )
    mock.get_checkpoint_archive_url = AsyncMock(
        return_value=MagicMock(url="https://example.com/download", expires_at="2026-01-02T00:00:00Z")
    )
    mock.get_checkpoint_archive_url_from_tinker_path = AsyncMock(
        return_value=MagicMock(url="https://example.com/download", expires_at="2026-01-02T00:00:00Z")
    )
    mock.get_weights_info_by_tinker_path = AsyncMock(
        return_value=MagicMock(base_model="Qwen/Qwen3-8B", is_lora=True, lora_rank=32)
    )
    mock.delete_checkpoint = AsyncMock(return_value=None)
    mock.delete_checkpoint_from_tinker_path = AsyncMock(return_value=None)
    mock.publish_checkpoint = AsyncMock(return_value=None)
    mock.unpublish_checkpoint = AsyncMock(return_value=None)

    return mock


@pytest.fixture
def patch_client(mock_client):
    """Patch _client across all tool modules to return mock.

    Since tools import _client directly (from ._common import _client),
    we need to patch at each module where it's used.
    """
    patches = [
        patch("tinker_mcp.tools.training._client", return_value=mock_client),
        patch("tinker_mcp.tools.sampling._client", return_value=mock_client),
        patch("tinker_mcp.tools.server._client", return_value=mock_client),
        patch("tinker_mcp.tools.state._client", return_value=mock_client),
        patch("tinker_mcp.tools.tokenization._client", return_value=mock_client),
        patch("tinker_mcp.tools.sessions._client", return_value=mock_client),
        patch("tinker_mcp.tools.checkpoints._client", return_value=mock_client),
    ]

    for p in patches:
        p.start()

    yield mock_client

    for p in patches:
        p.stop()
