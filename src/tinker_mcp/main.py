# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""MCP server entrypoint."""

import asyncio
from collections.abc import Callable

from dotenv import load_dotenv


load_dotenv()

from tinker_mcp.server import main


def _get_loop_factory() -> Callable[[], asyncio.AbstractEventLoop] | None:
    """Return uvloop for 2-4x faster event loop if available."""
    try:
        import uvloop

        return uvloop.new_event_loop  # type: ignore[return-value]
    except ImportError:
        return None


def run() -> None:
    """Console entrypoint."""
    asyncio.run(main(), loop_factory=_get_loop_factory())


if __name__ == "__main__":
    run()
