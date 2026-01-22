# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tests for checkpoint management tools.

Key invariants:
1. List operations return checkpoint metadata
2. Download URLs are time-limited
3. Delete operations remove checkpoints
"""


class TestCheckpointList:
    """Listing checkpoints."""

    async def test_list_checkpoints(self, patch_client) -> None:
        """Lists checkpoints for a training run."""
        from tinker_mcp.tools.checkpoints import list_checkpoints

        result = await list_checkpoints(training_run_id="run-123")

        assert result.success is True
        patch_client.list_checkpoints.assert_called_once_with("run-123")

    async def test_list_user_checkpoints(self, patch_client) -> None:
        """Lists all user checkpoints."""
        from tinker_mcp.tools.checkpoints import list_user_checkpoints

        result = await list_user_checkpoints(limit=50, offset=0)

        assert result.success is True
        patch_client.list_user_checkpoints.assert_called_once()


class TestCheckpointDownload:
    """Checkpoint download URLs."""

    async def test_get_checkpoint_download_url(self, patch_client) -> None:
        """Gets download URL by checkpoint ID."""
        from tinker_mcp.tools.checkpoints import get_checkpoint_download_url

        result = await get_checkpoint_download_url(training_run_id="run-123", checkpoint_id="ckpt-001")

        assert result.success is True
        patch_client.get_checkpoint_archive_url.assert_called_once()

    async def test_get_checkpoint_download_url_by_path(self, patch_client) -> None:
        """Gets download URL by tinker path."""
        from tinker_mcp.tools.checkpoints import get_checkpoint_download_url_by_path

        result = await get_checkpoint_download_url_by_path(tinker_path="tinker://run-123/weights/000")

        assert result.success is True
        patch_client.get_checkpoint_archive_url_from_tinker_path.assert_called_once()


class TestCheckpointInfo:
    """Checkpoint metadata retrieval."""

    async def test_get_weights_info(self, patch_client) -> None:
        """Gets weights info from tinker path."""
        from tinker_mcp.tools.checkpoints import get_weights_info

        result = await get_weights_info(tinker_path="tinker://run-123/weights/000")

        assert result.success is True
        patch_client.get_weights_info_by_tinker_path.assert_called_once()


class TestCheckpointDelete:
    """Checkpoint deletion."""

    async def test_delete_checkpoint(self, patch_client) -> None:
        """Deletes checkpoint by ID."""
        from tinker_mcp.tools.checkpoints import delete_checkpoint

        result = await delete_checkpoint(training_run_id="run-123", checkpoint_id="ckpt-001")

        assert result.success is True
        assert result.data.action == "deleted"
        assert result.data.target == "ckpt-001"
        patch_client.delete_checkpoint.assert_called_once()

    async def test_delete_checkpoint_by_path(self, patch_client) -> None:
        """Deletes checkpoint by tinker path."""
        from tinker_mcp.tools.checkpoints import delete_checkpoint_by_path

        result = await delete_checkpoint_by_path(tinker_path="tinker://run-123/weights/000")

        assert result.success is True
        patch_client.delete_checkpoint_from_tinker_path.assert_called_once()


class TestCheckpointPublish:
    """Checkpoint publishing."""

    async def test_publish_checkpoint(self, patch_client) -> None:
        """Publishes checkpoint for sharing."""
        from tinker_mcp.tools.checkpoints import publish_checkpoint

        result = await publish_checkpoint(tinker_path="tinker://run-123/weights/000")

        assert result.success is True
        patch_client.publish_checkpoint.assert_called_once()

    async def test_unpublish_checkpoint(self, patch_client) -> None:
        """Unpublishes checkpoint."""
        from tinker_mcp.tools.checkpoints import unpublish_checkpoint

        result = await unpublish_checkpoint(tinker_path="tinker://run-123/weights/000")

        assert result.success is True
        patch_client.unpublish_checkpoint.assert_called_once()
