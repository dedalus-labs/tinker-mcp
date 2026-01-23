# Tinker MCP

AI agents that fine-tune LLMs.

## What This Does

This MCP server gives your AI agents full control over [Tinker](https://thinkingmachines.ai/tinker/)'s distributed training infrastructure. Create training runs, execute forward/backward passes, update weights, sample from checkpoints, **all through natural language.**

An AI agent can now autonomously improve models based on user feedback, experiment with training strategies, or orchestrate entire RLHF pipelines.

## Quick Start

```bash
export TINKER_API_KEY=your_key_here
uv run tinker-mcp
```

Use the **[Dedalus MCP framework](https://docs.dedaluslabs.ai/dmcp)** to orchestrate it alongside other tools.

## DAuth (Dedalus Auth)

Multi-tenant MCP authentication requires the Dedalus SDK. Credentials are encrypted client-side and decrypted in a secure enclave at dispatch time. See `src/client.py` for a working example:

```python
from dedalus_labs import AsyncDedalus, DedalusRunner
from dedalus_mcp.auth import Connection, SecretKeys, SecretValues

# Define connection schema
tinker = Connection(
    name="tinker",
    secrets=SecretKeys(token="TINKER_API_KEY"),
    base_url="https://api.thinkingmachines.ai",
    auth_header_name="X-API-Key",
    auth_header_format="{api_key}",
)

# Bind credentials (encrypted client-side)
tinker_credentials = SecretValues(tinker, token=os.getenv("TINKER_API_KEY", ""))

# Use with DedalusRunner
client = AsyncDedalus(api_key=DEDALUS_API_KEY, base_url=API_URL, as_base_url=AS_URL)
runner = DedalusRunner(client)

result = await runner.run(
    input="Train a LoRA on Qwen3-8B...",
    model="openai/gpt-4.1",
    mcp_servers=["dedalus/tinker-mcp"],
    credentials=[tinker_credentials],
)
```

For custom runners or lower-level SDK usage, see [docs.dedaluslabs.ai](https://docs.dedaluslabs.ai).

## Environment

```bash
TINKER_API_KEY=...  # Required. Get one at https://tinker-console.thinkingmachines.ai/keys.
```

## Tools

44 tools covering the full Tinker training lifecycle:

- **Training**: Create LoRA sessions, forward/backward passes (including custom loss), optimizer steps
- **Sampling**: Generate text, compute logprobs (including top-k for distillation), create inference clients
- **State**: Save/load checkpoints, manage training state
- **Data**: Tokenize, decode, prepare training examples
- **Management**: List runs, checkpoints, sessions; publish/unpublish weights
- **Utilities**: Recommended learning rates, renderer selection, LR schedules, model metadata

This is a reference implementation using the [Dedalus MCP](https://github.com/dedalus-labs/dedalus-mcp) framework. Fork it, extend it, or use it as a template for your own MCP servers.
