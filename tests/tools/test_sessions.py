# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for session management tools.

Key invariants:
1. List operations support pagination
2. Get operations return detailed metadata
"""


class TestTrainingRunList:
    """Listing and retrieving training runs."""

    async def test_list_training_runs(self, patch_client) -> None:
        """Lists user's training runs."""
        from tinker_mcp.tools.sessions import list_training_runs

        result = await list_training_runs(limit=20, offset=0)

        assert result.success is True
        patch_client.list_training_runs.assert_called_once()

    async def test_get_training_run(self, patch_client) -> None:
        """Gets training run by ID."""
        from tinker_mcp.tools.sessions import get_training_run

        result = await get_training_run(training_run_id="run-123")

        assert result.success is True
        patch_client.get_training_run.assert_called_once_with("run-123")

    async def test_get_training_run_by_path(self, patch_client) -> None:
        """Gets training run by tinker path."""
        from tinker_mcp.tools.sessions import get_training_run_by_path

        result = await get_training_run_by_path(tinker_path="tinker://run-123/weights/000")

        assert result.success is True
        patch_client.get_training_run_by_tinker_path.assert_called_once()


class TestSessionList:
    """Listing and retrieving sessions."""

    async def test_list_sessions(self, patch_client) -> None:
        """Lists user's sessions."""
        from tinker_mcp.tools.sessions import list_sessions

        result = await list_sessions(limit=20, offset=0)

        assert result.success is True
        patch_client.list_sessions.assert_called_once()

    async def test_get_session(self, patch_client) -> None:
        """Gets session by ID."""
        from tinker_mcp.tools.sessions import get_session

        result = await get_session(session_id="sess-123")

        assert result.success is True
        patch_client.get_session.assert_called_once_with("sess-123")


class TestSamplerInfo:
    """Sampler information retrieval."""

    async def test_get_sampler(self, patch_client) -> None:
        """Gets sampler by ID."""
        from tinker_mcp.tools.sessions import get_sampler

        result = await get_sampler(sampler_id="sampler-123")

        assert result.success is True
        patch_client.get_sampler.assert_called_once_with("sampler-123")
