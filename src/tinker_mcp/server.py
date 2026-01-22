# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""MCP server entrypoint.

Exposes Tinker LLM fine-tuning tools via Dedalus MCP framework.
Credentials (TINKER_API_KEY) provided by clients at runtime via DAuth.
No server-side environment variables required for credentials.

API docs: https://tinker-docs.thinkingmachines.ai/
"""

import os

from dedalus_mcp import MCPServer
from dedalus_mcp.server import TransportSecuritySettings

from tinker_mcp.tools import all_tools
from tinker_mcp.tools._common import tinker


instructions = """Tinker MCP server for LLM fine-tuning.

Tinker enables distributed GPU training from simple Python scripts on CPU machines.
Use this server to:
- Create and manage LoRA training sessions
- Execute training steps (forward, backward, optimization)
- Sample from trained models
- Manage checkpoints and weights
- Query training run information

Supported models include Qwen3, Llama3, DeepSeek, and more.
See https://tinker-docs.thinkingmachines.ai/ for full documentation."""


def create_server() -> MCPServer:
    """Create MCP server with Tinker connection."""
    as_url = os.getenv("DEDALUS_AS_URL", "https://as.dedaluslabs.ai")
    return MCPServer(
        name="tinker-mcp",
        version="1.0.0",
        instructions=instructions,
        connections=[tinker],
        http_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        streamable_http_stateless=True,
        authorization_server=as_url,
    )


async def main() -> None:
    """Start MCP server."""
    server = create_server()
    server.collect(*all_tools)
    await server.serve(port=8080)
