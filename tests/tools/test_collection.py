# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for tool collection exports.

Key invariants:
1. all_tools contains all tools
2. Individual tool lists have expected counts
"""


class TestToolCollection:
    """Tool export verification."""

    def test_all_tools_export(self) -> None:
        """all_tools contains 30+ tools."""
        from tinker_mcp.tools import all_tools

        assert len(all_tools) > 30

    def test_individual_tool_lists(self) -> None:
        """Each tool category has expected count."""
        from tinker_mcp.tools import (
            checkpoint_tools,
            sampling_tools,
            server_tools,
            session_tools,
            state_tools,
            tokenization_tools,
            training_tools,
        )

        assert len(server_tools) == 2
        assert len(training_tools) == 8
        assert len(tokenization_tools) == 4
        assert len(state_tools) == 4
        assert len(sampling_tools) == 6
        assert len(checkpoint_tools) == 9
        assert len(session_tools) == 6
