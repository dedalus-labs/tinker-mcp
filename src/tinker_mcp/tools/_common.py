# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Shared utilities for Tinker MCP tools.

Defines the Tinker Connection and request helpers.

Architecture:
- Connection: Schema declaring what secrets are needed (server never sees values)
- _req(): Uses ctx.dispatch() for DAuth - credentials decrypted only in secure enclave
- _client(): SDK wrapper for local development/testing (won't work with DAuth)

For deployment, tools use _req(). For local testing, use _client().
"""

import dataclasses
from typing import Any

from dedalus_mcp import HttpMethod, HttpRequest, get_context
from dedalus_mcp.auth import Connection, SecretKeys
from pydantic.dataclasses import dataclass

from tinker_mcp.tinker_client import TinkerClient, TinkerError


# --- Connection ---

# Tinker API connection schema
# Server declares what secrets are needed; actual values provided by client via DAuth
tinker = Connection(
    name="tinker",
    secrets=SecretKeys(api_key="TINKER_API_KEY"),
    base_url="https://tinker.thinkingmachines.dev/services/tinker-prod",
    auth_header_name="X-API-Key",
    auth_header_format="{api_key}",
)


# --- Result type ---


@dataclass(frozen=True)
class TinkerResult:
    """Tinker API result type."""

    success: bool
    data: Any = None
    error: str | None = None


# --- Request helpers ---


async def _req(method: HttpMethod, path: str, body: Any = None) -> TinkerResult:
    """Execute Tinker API request via DAuth.

    Credentials are encrypted client-side, decrypted in secure enclave at dispatch.
    Server never sees the actual API key.
    """
    ctx = get_context()
    resp = await ctx.dispatch("tinker", HttpRequest(method=method, path=path, body=body))
    if resp.success and resp.response:
        return TinkerResult(success=True, data=resp.response.body)
    return TinkerResult(success=False, error=resp.error.message if resp.error else "Request failed")


def _client() -> TinkerClient:
    """Create SDK client for local development.

    NOTE: SDK client won't work with DAuth. Use _req() for deployment.
    This is only for local testing where you set TINKER_API_KEY env var.
    """
    return TinkerClient()


async def _call(method: Any, *args: Any, **kwargs: Any) -> TinkerResult:
    """Call a TinkerClient method and wrap result in TinkerResult.

    NOTE: This uses the SDK client, not DAuth. For deployment, tools should
    use _req() directly.
    """
    try:
        result = await method(*args, **kwargs)
        if dataclasses.is_dataclass(result) and not isinstance(result, type):
            data = dataclasses.asdict(result)
        else:
            data = result
        return TinkerResult(success=True, data=data)
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


__all__ = ["HttpMethod", "TinkerClient", "TinkerError", "TinkerResult", "_call", "_client", "_req", "tinker"]
