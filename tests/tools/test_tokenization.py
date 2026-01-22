# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for tokenization tools.

Key invariants:
1. Tokenize returns token IDs for text
2. Decode reconstructs text from tokens
3. Prepare functions format data for training
"""


class TestTokenization:
    """Basic tokenize and decode operations."""

    async def test_tokenize(self, patch_client) -> None:
        """Text is tokenized to token IDs."""
        from tinker_mcp.tools.tokenization import tokenize

        result = await tokenize(training_run_id="run-123", text="Hello world")

        assert result.success is True
        assert result.data.tokens == [1, 2, 3, 4, 5]
        assert result.data.num_tokens == 5
        patch_client.tokenize.assert_called_once()

    async def test_decode(self, patch_client) -> None:
        """Token IDs are decoded to text."""
        from tinker_mcp.tools.tokenization import decode

        result = await decode(training_run_id="run-123", tokens=[1, 2, 3])

        assert result.success is True
        assert result.data.text == "Hello world"
        patch_client.decode.assert_called_once()


class TestDataPreparation:
    """Preparing training examples."""

    async def test_prepare_training_example(self, patch_client) -> None:
        """Formats prompt/completion for SFT."""
        from tinker_mcp.tools.tokenization import prepare_training_example

        result = await prepare_training_example(training_run_id="run-123", prompt="Hello", completion="world")

        assert result.success is True
        assert "model_input" in result.data
        patch_client.prepare_training_example.assert_called_once()

    async def test_prepare_rl_example(self, patch_client) -> None:
        """Formats prompt/completion/reward for RL."""
        from tinker_mcp.tools.tokenization import prepare_rl_example

        result = await prepare_rl_example(training_run_id="run-123", prompt="Hello", completion="world", reward=1.0)

        assert result.success is True
        patch_client.prepare_rl_example.assert_called_once()
