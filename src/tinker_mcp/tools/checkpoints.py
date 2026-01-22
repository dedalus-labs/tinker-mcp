# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Checkpoint management tools."""

from dedalus_mcp import tool
from dedalus_mcp.types import ToolAnnotations

from tinker_mcp.tinker_types import CheckpointActionResult

from ._common import TinkerError, TinkerResult, _call, _client


@tool(
    description="List checkpoints for a training run",
    tags=["checkpoint", "list", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_checkpoints(training_run_id: str) -> TinkerResult:
    """List checkpoints for a training run.

    Args:
        training_run_id: Training run ID

    Returns:
        TinkerResult with checkpoints list

    """
    return await _call(_client().list_checkpoints, training_run_id)


@tool(
    description="List all your checkpoints across training runs",
    tags=["checkpoint", "list", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_user_checkpoints(limit: int = 100, offset: int = 0) -> TinkerResult:
    """List all your checkpoints.

    Args:
        limit: Maximum checkpoints to return
        offset: Pagination offset

    Returns:
        TinkerResult with checkpoints list

    """
    return await _call(_client().list_user_checkpoints, limit=limit, offset=offset)


@tool(
    description="Get download URL for checkpoint (LoRA weights). Use to export for external inference.",
    tags=["checkpoint", "download", "read", "export", "deploy"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_checkpoint_download_url(training_run_id: str, checkpoint_id: str) -> TinkerResult:
    """Get signed URL to download checkpoint archive.

    Args:
        training_run_id: Training run ID
        checkpoint_id: Checkpoint ID

    Returns:
        TinkerResult with url and expires_at

    """
    return await _call(_client().get_checkpoint_archive_url, training_run_id, checkpoint_id)


@tool(
    description="Get signed URL to download checkpoint using Tinker path",
    tags=["checkpoint", "download", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_checkpoint_download_url_by_path(tinker_path: str) -> TinkerResult:
    """Get signed URL to download checkpoint archive using Tinker path.

    Args:
        tinker_path: Tinker path to checkpoint

    Returns:
        TinkerResult with url and expires_at

    """
    return await _call(_client().get_checkpoint_archive_url_from_tinker_path, tinker_path)


@tool(
    description="Get weights/checkpoint metadata from a Tinker path",
    tags=["checkpoint", "info", "read"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def get_weights_info(tinker_path: str) -> TinkerResult:
    """Get metadata about saved weights from a Tinker path.

    Useful for inspecting a checkpoint before loading it.

    Args:
        tinker_path: Tinker path (e.g., "tinker://run-id/weights/000")

    Returns:
        TinkerResult with base_model, is_lora, lora_rank, train_* flags

    """
    return await _call(_client().get_weights_info_by_tinker_path, tinker_path)


@tool(
    description="Delete a checkpoint",
    tags=["checkpoint", "delete", "write"],
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True),
)
async def delete_checkpoint(training_run_id: str, checkpoint_id: str) -> TinkerResult:
    """Delete a checkpoint.

    Args:
        training_run_id: Training run ID
        checkpoint_id: Checkpoint ID

    Returns:
        TinkerResult with success status

    """
    try:
        client = _client()
        await client.delete_checkpoint(training_run_id, checkpoint_id)
        return TinkerResult(success=True, data=CheckpointActionResult(action="deleted", target=checkpoint_id))
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Delete a checkpoint using its Tinker path",
    tags=["checkpoint", "delete", "write"],
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True),
)
async def delete_checkpoint_by_path(tinker_path: str) -> TinkerResult:
    """Delete a checkpoint using its Tinker path.

    Args:
        tinker_path: Tinker path to checkpoint (e.g., "tinker://run-id/weights/000")

    Returns:
        TinkerResult with success status

    """
    try:
        client = _client()
        await client.delete_checkpoint_from_tinker_path(tinker_path)
        return TinkerResult(success=True, data=CheckpointActionResult(action="deleted", target=tinker_path))
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Make checkpoint public. Other users can load/train from it.",
    tags=["checkpoint", "publish", "write", "share", "community"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def publish_checkpoint(tinker_path: str) -> TinkerResult:
    """Publish a checkpoint for public access.

    Args:
        tinker_path: Tinker path to checkpoint

    Returns:
        TinkerResult with success status

    """
    try:
        client = _client()
        await client.publish_checkpoint(tinker_path)
        return TinkerResult(success=True, data=CheckpointActionResult(action="published", target=tinker_path))
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="Revoke public access to a checkpoint",
    tags=["checkpoint", "publish", "write"],
    annotations=ToolAnnotations(readOnlyHint=False),
)
async def unpublish_checkpoint(tinker_path: str) -> TinkerResult:
    """Revoke public access to a checkpoint.

    Args:
        tinker_path: Tinker path to checkpoint

    Returns:
        TinkerResult with success status

    """
    try:
        client = _client()
        await client.unpublish_checkpoint(tinker_path)
        return TinkerResult(success=True, data=CheckpointActionResult(action="unpublished", target=tinker_path))
    except TinkerError as e:
        return TinkerResult(success=False, error=str(e))


checkpoint_tools = [
    list_checkpoints,
    list_user_checkpoints,
    get_checkpoint_download_url,
    get_checkpoint_download_url_by_path,
    get_weights_info,
    delete_checkpoint,
    delete_checkpoint_by_path,
    publish_checkpoint,
    unpublish_checkpoint,
]
