# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Server capabilities and health check tools."""

from dedalus_mcp import HttpMethod, tool
from dedalus_mcp.types import ToolAnnotations

from ._common import TinkerResult, _req


@tool(
    description="Get Tinker server capabilities including supported models and features",
    tags=["server", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def get_server_capabilities() -> TinkerResult:
    """Query server capabilities and supported models.

    Returns:
        TinkerResult with models, features, and limits

    """
    return await _req(HttpMethod.GET, "/api/v1/get_server_capabilities")


@tool(
    description="Check if the Tinker API server is healthy and responding",
    tags=["server", "health", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def health_check() -> TinkerResult:
    """Check Tinker API server health status.

    Returns:
        TinkerResult with status (ok, degraded, unhealthy) and message

    """
    return await _req(HttpMethod.GET, "/api/v1/healthz")


server_tools = [get_server_capabilities, health_check]
