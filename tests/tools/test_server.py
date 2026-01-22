# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for server capability tools."""


class TestServerCapabilities:
    """Server capability and health check tools."""

    async def test_get_server_capabilities(self, patch_client) -> None:
        """Returns available models and features."""
        from tinker_mcp.tools.server import get_server_capabilities

        result = await get_server_capabilities()

        assert result.success is True
        patch_client.get_server_capabilities.assert_called_once()

    async def test_health_check(self, patch_client) -> None:
        """Returns server health status."""
        from tinker_mcp.tools.server import health_check

        result = await health_check()

        assert result.success is True
        patch_client.health_check.assert_called_once()
