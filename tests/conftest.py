# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Pytest fixtures and mocks for tinker-mcp tests."""

from __future__ import annotations

from contextlib import nullcontext
import os
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest


if TYPE_CHECKING:
    from tinker_mcp.tinker_client import TinkerClient


# --- Pyleak helpers for async debugging ---


def _has_pyleak() -> bool:
    """Check if pyleak is installed."""
    try:
        import pyleak  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.fixture
def no_blocking() -> Any:
    """Warns on event loop blocking (sync code in async context)."""
    if not _has_pyleak():
        return nullcontext()
    from pyleak import no_event_loop_blocking

    return no_event_loop_blocking(action="warn", threshold=0.1)


@pytest.fixture
def no_task_leaks() -> Any:
    """Warns on leaked asyncio tasks."""
    if not _has_pyleak():
        return nullcontext()
    from pyleak import no_task_leaks as _no_task_leaks

    return _no_task_leaks(action="warn")


# --- Markers and CLI options ---


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line("markers", "integration: mark test as integration test (requires TINKER_API_KEY)")
    config.addinivalue_line("markers", "network: mark test as network test (requires TINKER_API_KEY)")
    config.addinivalue_line("markers", "expensive: mark test as expensive (allocates GPU resources)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip integration/network tests unless explicitly enabled."""
    run_integration = config.getoption("--run-integration", default=False)
    run_network = config.getoption("--run-network", default=False)
    run_expensive = config.getoption("--run-expensive", default=False)

    skip_integration = pytest.mark.skip(reason="need --run-integration option to run")
    skip_network = pytest.mark.skip(reason="need --run-network option to run")
    skip_expensive = pytest.mark.skip(reason="need --run-expensive option to run")

    for item in items:
        if "integration" in item.keywords and not run_integration:
            item.add_marker(skip_integration)
        if "network" in item.keywords and not run_network:
            item.add_marker(skip_network)
        if "expensive" in item.keywords and not run_expensive:
            item.add_marker(skip_expensive)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add CLI options for test categories."""
    parser.addoption(
        "--run-integration", action="store_true", default=False, help="Run integration tests (requires TINKER_API_KEY)"
    )
    parser.addoption(
        "--run-network", action="store_true", default=False, help="Run network tests (requires TINKER_API_KEY)"
    )
    parser.addoption(
        "--run-expensive", action="store_true", default=False, help="Run expensive tests (allocates GPU resources)"
    )


# --- Mock fixtures ---


@pytest.fixture
def mock_tinker_sdk() -> MagicMock:
    """Create a mock tinker SDK module."""
    mock_sdk = MagicMock()
    mock_sdk.TinkerError = Exception
    mock_sdk.ModelInput = MagicMock()
    mock_sdk.ModelInput.from_ints = MagicMock(return_value=MagicMock())
    mock_sdk.Datum = MagicMock()
    mock_sdk.TensorData = MagicMock()
    mock_sdk.AdamParams = MagicMock()
    mock_sdk.SamplingParams = MagicMock()
    return mock_sdk


@pytest.fixture
def mock_service_client() -> MagicMock:
    """Create a mock ServiceClient."""
    mock = MagicMock()

    caps_response = MagicMock()
    caps_response.supported_models = [MagicMock(model_name="Qwen/Qwen3-8B")]
    mock.get_server_capabilities.return_value = caps_response

    health_response = MagicMock()
    health_response.status = "ok"
    mock.health_check = MagicMock(return_value=health_response)

    training_client = MagicMock()
    training_info = MagicMock()
    training_info.model_id = "run-123"
    training_info.model_data = MagicMock(arch="transformer", model_name="Qwen/Qwen3-8B", tokenizer_id="Qwen/Qwen3-8B")
    training_client.get_info.return_value = training_info
    mock.create_lora_training_client.return_value = training_client

    mock.create_sampling_client.return_value = MagicMock()
    mock.create_rest_client.return_value = MagicMock()

    return mock


@pytest.fixture
def mock_training_client() -> MagicMock:
    """Create a mock TrainingClient."""
    mock = MagicMock()

    info = MagicMock()
    info.model_id = "run-123"
    info.model_data = MagicMock(arch="transformer", model_name="Qwen/Qwen3-8B", tokenizer_id="Qwen/Qwen3-8B")
    mock.get_info.return_value = info

    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    tokenizer.decode.return_value = "Hello world"
    mock.get_tokenizer.return_value = tokenizer

    forward_result = MagicMock()
    forward_result.metrics = {"loss:sum": 1.5}
    forward_future = MagicMock()
    forward_future.result.return_value = forward_result
    mock.forward.return_value = forward_future

    fwdbwd_result = MagicMock()
    fwdbwd_result.metrics = {"loss:sum": 1.5}
    fwdbwd_future = MagicMock()
    fwdbwd_future.result.return_value = fwdbwd_result
    mock.forward_backward.return_value = fwdbwd_future

    optim_result = MagicMock()
    optim_result.metrics = {"grad_norm": 0.5}
    optim_future = MagicMock()
    optim_future.result.return_value = optim_result
    mock.optim_step.return_value = optim_future

    save_result = MagicMock()
    save_result.path = "tinker://run-123/weights/000"
    save_future = MagicMock()
    save_future.result.return_value = save_result
    mock.save_state.return_value = save_future

    load_future = MagicMock()
    load_future.result.return_value = None
    mock.load_state.return_value = load_future
    mock.load_state_with_optimizer.return_value = load_future

    sampler_save_result = MagicMock()
    sampler_save_result.path = "tinker://run-123/sampler/000"
    sampler_save_future = MagicMock()
    sampler_save_future.result.return_value = sampler_save_result
    mock.save_weights_for_sampler.return_value = sampler_save_future

    return mock


@pytest.fixture
def mock_sampling_client() -> MagicMock:
    """Create a mock SamplingClient."""
    mock = MagicMock()

    tokenizer = MagicMock()
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    tokenizer.decode.return_value = "Hello world"
    mock.get_tokenizer.return_value = tokenizer

    sample_result = MagicMock()
    seq = MagicMock()
    seq.tokens = [6, 7, 8, 9, 10]
    seq.stop_reason = "length"
    seq.logprobs = [-0.5, -0.6, -0.7, -0.8, -0.9]
    sample_result.sequences = [seq]
    sample_result.samples = [seq]
    sample_result.prompt_logprobs = [-0.1, -0.2, -0.3, -0.4, -0.5]
    sample_future = MagicMock()
    sample_future.result.return_value = sample_result
    mock.sample.return_value = sample_future

    logprobs_future = MagicMock()
    logprobs_future.result.return_value = [-0.1, -0.2, -0.3, -0.4, -0.5]
    mock.compute_logprobs.return_value = logprobs_future

    return mock


@pytest.fixture
def mock_rest_client() -> MagicMock:
    """Create a mock RestClient."""
    mock = MagicMock()

    training_run = MagicMock()
    training_run.training_run_id = "run-123"
    training_run.base_model = "Qwen/Qwen3-8B"
    training_run.is_lora = True
    training_run.lora_rank = 32
    training_run.user_metadata = {"name": "test"}
    training_run_future = MagicMock()
    training_run_future.result.return_value = training_run
    mock.get_training_run.return_value = training_run_future
    mock.get_training_run_by_tinker_path.return_value = training_run_future

    weights_info = MagicMock()
    weights_info.base_model = "Qwen/Qwen3-8B"
    weights_info.is_lora = True
    weights_info.lora_rank = 32
    weights_info.train_mlp = True
    weights_info.train_attn = True
    weights_info.train_unembed = False
    weights_info_future = MagicMock()
    weights_info_future.result.return_value = weights_info
    mock.get_weights_info_by_tinker_path.return_value = weights_info_future

    list_runs_response = MagicMock()
    list_runs_response.training_runs = [training_run]
    list_runs_response.cursor = MagicMock(total_count=1)
    list_runs_future = MagicMock()
    list_runs_future.result.return_value = list_runs_response
    mock.list_training_runs.return_value = list_runs_future

    checkpoint = MagicMock()
    checkpoint.checkpoint_id = "ckpt-001"
    checkpoint.checkpoint_type = "training"
    checkpoint.tinker_path = "tinker://run-123/weights/000"
    checkpoint.time = "2026-01-01T00:00:00Z"
    checkpoint.size_bytes = 1024
    checkpoint.public = False
    list_ckpts_response = MagicMock()
    list_ckpts_response.checkpoints = [checkpoint]
    list_ckpts_future = MagicMock()
    list_ckpts_future.result.return_value = list_ckpts_response
    mock.list_checkpoints.return_value = list_ckpts_future
    mock.list_user_checkpoints.return_value = list_ckpts_future

    archive_url = MagicMock()
    archive_url.url = "https://example.com/download"
    archive_url.expires = "2026-01-02T00:00:00Z"
    archive_url_future = MagicMock()
    archive_url_future.result.return_value = archive_url
    mock.get_checkpoint_archive_url.return_value = archive_url_future
    mock.get_checkpoint_archive_url_from_tinker_path.return_value = archive_url_future

    delete_future = MagicMock()
    delete_future.result.return_value = None
    mock.delete_checkpoint.return_value = delete_future
    mock.delete_checkpoint_from_tinker_path.return_value = delete_future
    mock.publish_checkpoint_from_tinker_path.return_value = delete_future
    mock.unpublish_checkpoint_from_tinker_path.return_value = delete_future

    session = MagicMock()
    session.session_id = "sess-123"
    session.training_run_ids = ["run-123"]
    session.sampler_ids = ["sampler-123"]
    session_future = MagicMock()
    session_future.result.return_value = session
    mock.get_session.return_value = session_future

    list_sessions_response = MagicMock()
    list_sessions_response.sessions = ["sess-123"]
    list_sessions_future = MagicMock()
    list_sessions_future.result.return_value = list_sessions_response
    mock.list_sessions.return_value = list_sessions_future

    sampler = MagicMock()
    sampler.sampler_id = "sampler-123"
    sampler.base_model = "Qwen/Qwen3-8B"
    sampler.model_path = "tinker://run-123/sampler/000"
    sampler_future = MagicMock()
    sampler_future.result.return_value = sampler
    mock.get_sampler.return_value = sampler_future

    return mock


@pytest.fixture
def mock_tinker_client(
    mock_tinker_sdk: MagicMock,
    mock_service_client: MagicMock,
    mock_training_client: MagicMock,
    mock_sampling_client: MagicMock,
    mock_rest_client: MagicMock,
) -> MagicMock:
    """Create a fully mocked TinkerClient."""
    with patch.dict(os.environ, {"TINKER_API_KEY": "test-key"}):
        from tinker_mcp.tinker_client import TinkerClient

        with (
            patch("tinker_mcp.tinker_client.tinker_sdk", mock_tinker_sdk),
            patch("tinker_mcp.tinker_client.ServiceClient", return_value=mock_service_client),
        ):
            client = TinkerClient(api_key="test-key")
            client._service_client = mock_service_client
            client._training_clients["run-123"] = mock_training_client
            client._sampling_clients["sampler-123"] = mock_sampling_client
            mock_service_client.create_rest_client.return_value = mock_rest_client
            yield client


# --- Integration test fixtures ---


@pytest.fixture
def real_tinker_client() -> TinkerClient:
    """Create a real TinkerClient for integration tests.

    Requires TINKER_API_KEY environment variable.
    """
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        pytest.skip("TINKER_API_KEY not set")

    from tinker_mcp.tinker_client import TinkerClient

    return TinkerClient(api_key=api_key)
