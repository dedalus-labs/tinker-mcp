# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Sample MCP client demonstrating Dedalus Auth (DAuth).

DAuth (Dedalus Auth):
    Multi-tenant MCP authentication requires the Dedalus SDK. Generic MCP clients
    are spec-compliant but don't support credential injection.

    This file demonstrates DAuth: credentials encrypted client-side, decrypted
    in a secure enclave at dispatch time. The server NEVER sees the actual API key.

    For custom runners or lower-level SDK usage, see https://docs.dedaluslabs.ai

Environment variables:
    DEDALUS_API_KEY: Your Dedalus API key (dsk_*)
    DEDALUS_API_URL: API base URL
    DEDALUS_AS_URL: Authorization server URL
    TINKER_API_KEY: Tinker API key for model training
"""

import asyncio
import os

from dotenv import load_dotenv


load_dotenv()

from dedalus_labs import AsyncDedalus, DedalusRunner
from dedalus_mcp.auth import Connection, SecretKeys, SecretValues


def get_env(key: str) -> str:
    """Get required env var or raise."""
    val = os.getenv(key)
    if not val:
        raise ValueError(f"Missing required environment variable: {key}")
    return val


API_URL = get_env("DEDALUS_API_URL")
AS_URL = get_env("DEDALUS_AS_URL")
DEDALUS_API_KEY = os.getenv("DEDALUS_API_KEY")

# Connection: schema for Tinker API (must match server's Connection definition)
tinker = Connection(
    name="tinker",
    secrets=SecretKeys(api_key="TINKER_API_KEY"),
    base_url="https://tinker.thinkingmachines.dev/services/tinker-prod",
    auth_header_name="X-API-Key",
    auth_header_format="{api_key}",
)

# SecretValues: binds actual credentials to a Connection schema.
# Encrypted client-side, decrypted in secure enclave at dispatch time.
tinker_credentials = SecretValues(tinker, api_key=os.getenv("TINKER_API_KEY", ""))


async def main() -> None:
    """Demo using DedalusRunner."""
    client = AsyncDedalus(api_key=DEDALUS_API_KEY, base_url=API_URL, as_base_url=AS_URL)
    runner = DedalusRunner(client)

    result = await runner.run(
        input="Get server capabilities to see which models are available for training.",
        model="anthropic/claude-4.5-opus",
        mcp_servers=["dedalus/tinker-mcp"],
        credentials=[tinker_credentials],
    )

    print("=== Model Output ===")
    print(result.output)

    if result.mcp_results:
        print("\n=== MCP Tool Results ===")
        for r in result.mcp_results:
            print(f"  {r.tool_name} ({r.duration_ms}ms): {str(r.result)[:200]}")


if __name__ == "__main__":
    asyncio.run(main())
