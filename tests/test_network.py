# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Network tests for Tinker API.

Tests actual network requests to Tinker API. Requires TINKER_API_KEY.
Run with: pytest tests/test_network.py -v

These tests validate the TinkerClient wrapper works correctly with the real API.
"""

import os

import pytest

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def api_key() -> str:
    """Get API key or skip."""
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        pytest.skip("TINKER_API_KEY not set")
    return key


@pytest.fixture(scope="module")
def client(api_key: str):
    """Create TinkerClient with real credentials."""
    from tinker_mcp.tinker_client import TinkerClient

    return TinkerClient(api_key=api_key)


class TestServerCapabilities:
    """Server capability queries (read-only, safe)."""

    async def test_get_server_capabilities(self, client) -> None:
        """Server returns supported models."""
        result = await client.get_server_capabilities()

        assert result.models is not None
        assert len(result.models) > 0
        print(f"Available models: {result.models}")

    async def test_health_check(self, client) -> None:
        """Server health check succeeds."""
        result = await client.health_check()

        assert result.status in ("ok", "degraded", "unhealthy")
        print(f"Server status: {result.status}")


class TestListingOperations:
    """Read-only listing operations."""

    async def test_list_training_runs(self, client) -> None:
        """List training runs succeeds."""
        result = await client.list_training_runs(limit=5)

        assert result.training_runs is not None
        print(f"Found {len(result.training_runs)} training runs")

    async def test_list_sessions(self, client) -> None:
        """List sessions succeeds."""
        result = await client.list_sessions(limit=5)

        assert result.sessions is not None
        print(f"Found {len(result.sessions)} sessions")

    async def test_list_user_checkpoints(self, client) -> None:
        """List user checkpoints succeeds."""
        result = await client.list_user_checkpoints(limit=5)

        assert result.checkpoints is not None
        print(f"Found {len(result.checkpoints)} checkpoints")


class TestSamplingClient:
    """Sampling client operations (allocates resources)."""

    @pytest.fixture
    async def sampler_id(self, client) -> str:
        """Create a sampling client for tests."""
        sampler_id = await client.create_sampling_client(base_model="Qwen/Qwen3-8B")
        print(f"Created sampler: {sampler_id}")
        return sampler_id

    async def test_create_sampling_client(self, client) -> None:
        """Create sampling client succeeds."""
        sampler_id = await client.create_sampling_client(base_model="Qwen/Qwen3-8B")

        assert sampler_id is not None
        assert isinstance(sampler_id, str)
        print(f"Sampler ID: {sampler_id}")

    async def test_sampler_tokenize_decode(self, client, sampler_id: str) -> None:
        """Tokenize and decode round-trip works."""
        text = "Hello, world!"
        tokens = await client.sampler_tokenize(sampler_id, text)

        assert tokens is not None
        assert len(tokens) > 0
        print(f"Tokenized '{text}' to {len(tokens)} tokens: {tokens[:10]}...")

        decoded = await client.sampler_decode(sampler_id, tokens)

        assert decoded is not None
        assert "hello" in decoded.lower() or "world" in decoded.lower()
        print(f"Decoded back to: '{decoded}'")

    async def test_sample_text(self, client, sampler_id: str) -> None:
        """Text sampling works."""
        from tinker_mcp.tinker_types import SamplingParams

        prompt_tokens = await client.sampler_tokenize(sampler_id, "The capital of France is")

        result = await client.sample(
            sampler_id,
            prompt_tokens=prompt_tokens,
            num_samples=1,
            sampling_params=SamplingParams(max_tokens=10, temperature=0.7),
        )

        assert result.sequences is not None
        assert len(result.sequences) > 0
        print(f"Generated {len(result.sequences)} sequences")
        for seq in result.sequences:
            print(f"  - {seq.token_ids[:10]}... (stop: {seq.stop_reason})")


class TestTrainingClient:
    """Training client operations (allocates GPU resources).

    These tests are expensive - they allocate GPU resources.
    Only run when explicitly requested.
    """

    @pytest.fixture
    async def training_run_id(self, client) -> str:
        """Create a LoRA training run for tests."""
        training_run_id = await client.create_lora_training_client(
            base_model="Qwen/Qwen3-8B",
            rank=8,
            train_mlp=True,
            train_attn=False,
            train_unembed=False,
        )
        print(f"Created training run: {training_run_id}")
        return training_run_id

    @pytest.mark.expensive
    async def test_create_lora_training(self, client) -> None:
        """Create LoRA training run succeeds."""
        training_run_id = await client.create_lora_training_client(
            base_model="Qwen/Qwen3-8B",
            rank=8,
        )

        assert training_run_id is not None
        assert isinstance(training_run_id, str)
        print(f"Training run ID: {training_run_id}")

    @pytest.mark.expensive
    async def test_get_training_info(self, client, training_run_id: str) -> None:
        """Get training info succeeds."""
        info = await client.get_training_info(training_run_id)

        assert info is not None
        print(f"Training info: arch={info.arch}, model={info.model_name}")

    @pytest.mark.expensive
    async def test_tokenize_decode(self, client, training_run_id: str) -> None:
        """Training client tokenize/decode works."""
        text = "Hello, world!"
        tokens = await client.tokenize(training_run_id, text)

        assert tokens is not None
        assert len(tokens) > 0
        print(f"Tokenized to {len(tokens)} tokens")

        decoded = await client.decode(training_run_id, tokens)

        assert decoded is not None
        print(f"Decoded back to: '{decoded}'")
