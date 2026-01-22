# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for sampling tools.

Key invariants:
1. Samplers are created with valid IDs
2. Sample returns sequences with stop reasons
3. Logprob computation returns probabilities
"""


class TestSamplerCreation:
    """Creating sampling clients."""

    async def test_create_sampling_client(self, patch_client) -> None:
        """Creates base model sampler."""
        from tinker_mcp.tools.sampling import create_sampling_client

        result = await create_sampling_client(base_model="Qwen/Qwen3-8B")

        assert result.success is True
        assert result.data.sampler_id == "sampler-123"
        patch_client.create_sampling_client.assert_called_once()

    async def test_save_and_create_sampler(self, patch_client) -> None:
        """Saves training weights and creates sampler."""
        from tinker_mcp.tools.sampling import save_and_create_sampler

        result = await save_and_create_sampler(training_run_id="run-123")

        assert result.success is True
        assert result.data.sampler_id == "sampler-456"
        patch_client.save_and_create_sampler.assert_called_once()


class TestSampling:
    """Text generation and logprob operations."""

    async def test_sample_text(self, patch_client) -> None:
        """Generates text from prompt tokens."""
        from tinker_mcp.tools.sampling import sample_text

        result = await sample_text(sampler_id="sampler-123", prompt_tokens=[1, 2, 3], num_samples=1)

        assert result.success is True
        patch_client.sample.assert_called_once()

    async def test_compute_logprobs(self, patch_client) -> None:
        """Computes logprobs for token sequence."""
        from tinker_mcp.tools.sampling import compute_logprobs

        result = await compute_logprobs(sampler_id="sampler-123", prompt_tokens=[1, 2, 3])

        assert result.success is True
        patch_client.compute_logprobs.assert_called_once()


class TestSamplerTokenization:
    """Sampler-specific tokenization."""

    async def test_sampler_tokenize(self, patch_client) -> None:
        """Tokenizes text via sampler."""
        from tinker_mcp.tools.sampling import sampler_tokenize

        result = await sampler_tokenize(sampler_id="sampler-123", text="Hello")

        assert result.success is True
        assert result.data.tokens == [1, 2, 3]
        patch_client.sampler_tokenize.assert_called_once()

    async def test_sampler_decode(self, patch_client) -> None:
        """Decodes tokens via sampler."""
        from tinker_mcp.tools.sampling import sampler_decode

        result = await sampler_decode(sampler_id="sampler-123", tokens=[1, 2, 3])

        assert result.success is True
        assert result.data.text == "Decoded text"
        patch_client.sampler_decode.assert_called_once()
