# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for error handling.

Key invariants:
1. TinkerError returns failure result
2. Error message is propagated
"""

from unittest.mock import AsyncMock


class TestErrorHandling:
    """Error propagation from client to tool result."""

    async def test_error_returns_failure(self, patch_client) -> None:
        """TinkerError is caught and returned as failure."""
        from tinker_mcp.tools._common import TinkerError
        from tinker_mcp.tools.server import get_server_capabilities

        patch_client.get_server_capabilities = AsyncMock(side_effect=TinkerError("API Error"))

        result = await get_server_capabilities()

        assert result.success is False
        assert "API Error" in result.error
