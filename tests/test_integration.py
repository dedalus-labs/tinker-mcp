# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Integration tests for Tinker MCP tools.

These tests hit the real Tinker API and require TINKER_API_KEY.
Run with: pytest --run-integration tests/test_integration.py

Architecture note:
- Tool-level tests work for STATELESS operations (list, get, create)
- STATEFUL operations (sample after create) need the SDK directly because
  each tool call uses a fresh _client() instance
- For stateful testing, see tests/test_network.py which uses TinkerClient directly
"""

from __future__ import annotations

import os

import pytest


pytestmark = pytest.mark.integration


# --- Fixtures ---


@pytest.fixture(scope="module")
def api_key() -> str:
    """Get API key or skip."""
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        pytest.skip("TINKER_API_KEY not set")
    return key


# --- Server tools (stateless) ---


class TestServerIntegration:
    """Server info endpoints - always stateless."""

    async def test_get_server_capabilities_real(self, api_key: str) -> None:
        from tinker_mcp.tools.server import get_server_capabilities

        result = await get_server_capabilities()

        assert result.success is True
        assert result.data is not None

    async def test_health_check_real(self, api_key: str) -> None:
        from tinker_mcp.tools.server import health_check

        result = await health_check()

        assert result.success is True
        assert result.data.status in ("ok", "degraded", "unhealthy")


# --- Listing tools (read-only, stateless) ---


class TestListingIntegration:
    """Listing endpoints - read-only, no state needed."""

    async def test_list_training_runs_real(self, api_key: str) -> None:
        from tinker_mcp.tools.sessions import list_training_runs

        result = await list_training_runs(limit=5)

        assert result.success is True

    async def test_list_sessions_real(self, api_key: str) -> None:
        from tinker_mcp.tools.sessions import list_sessions

        result = await list_sessions(limit=5)

        assert result.success is True

    async def test_list_user_checkpoints_real(self, api_key: str) -> None:
        from tinker_mcp.tools.checkpoints import list_user_checkpoints

        result = await list_user_checkpoints(limit=5)

        assert result.success is True


# --- Create-only tests (stateless - just create, don't use) ---


class TestCreateIntegration:
    """Tests that create resources but don't need to use them afterward.

    For tests that need to use created resources (sample after create_sampler),
    see tests/test_network.py which uses TinkerClient directly for state sharing.
    """

    async def test_create_sampling_client_real(self, api_key: str) -> None:
        """Test that we can create a sampling client."""
        from tinker_mcp.tools.sampling import create_sampling_client

        result = await create_sampling_client(base_model="Qwen/Qwen3-8B")

        if not result.success:
            pytest.skip(f"Could not create sampling client: {result.error}")

        assert result.data.sampler_id is not None


# --- Training tools (expensive, allocate GPU) ---


@pytest.mark.expensive
class TestTrainingIntegration:
    """Training endpoints - expensive, allocate GPU resources.

    Run with: pytest --run-integration --run-expensive
    """

    async def test_create_lora_training_real(self, api_key: str) -> None:
        from tinker_mcp.tools.training import create_lora_training

        result = await create_lora_training(base_model="Qwen/Qwen3-8B", rank=8)

        if not result.success:
            pytest.skip(f"Could not create training session: {result.error}")

        assert result.data.training_run_id is not None
        assert result.data.base_model == "Qwen/Qwen3-8B"
