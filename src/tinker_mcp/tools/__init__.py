# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tinker MCP tools organized by domain.

Usage:
    from tools import all_tools
    server.collect(*all_tools)

Or import specific tool groups:
    from tools.training import training_tools
    from tools.sampling import sampling_tools
"""

from .checkpoints import checkpoint_tools
from .sampling import sampling_tools
from .server import server_tools
from .sessions import session_tools
from .state import state_tools
from .tokenization import tokenization_tools
from .training import training_tools
from .utils import utils_tools


# All tools combined for easy collection
all_tools = [
    *server_tools,
    *training_tools,
    *tokenization_tools,
    *state_tools,
    *sampling_tools,
    *checkpoint_tools,
    *session_tools,
    *utils_tools,
]

__all__ = [
    "all_tools",
    "checkpoint_tools",
    "sampling_tools",
    "server_tools",
    "session_tools",
    "state_tools",
    "tokenization_tools",
    "training_tools",
    "utils_tools",
]
