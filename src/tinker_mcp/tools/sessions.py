# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Session and training run management tools."""

from dedalus_mcp import HttpMethod, tool
from dedalus_mcp.types import ToolAnnotations

from ._common import TinkerResult, _req


@tool(
    description="List your training runs",
    tags=["training", "list", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_training_runs(limit: int = 20, offset: int = 0) -> TinkerResult:
    """List your training runs.

    Args:
        limit: Maximum runs to return (default: 20)
        offset: Pagination offset

    Returns:
        TinkerResult with training_runs and total

    """
    return await _req(HttpMethod.GET, f"/api/v1/training_runs?limit={limit}&offset={offset}")


@tool(
    description="Get details about a training run",
    tags=["training", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_training_run(training_run_id: str) -> TinkerResult:
    """Get training run details.

    Args:
        training_run_id: Training run ID

    Returns:
        TinkerResult with training run info

    """
    return await _req(HttpMethod.GET, f"/api/v1/training_runs/{training_run_id}")


@tool(
    description="Get training run info from a Tinker path",
    tags=["training", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_training_run_by_path(tinker_path: str) -> TinkerResult:
    """Get training run info from a Tinker path.

    Args:
        tinker_path: Tinker path (e.g., "tinker://run-id/weights/000")

    Returns:
        TinkerResult with training run info

    """
    from urllib.parse import quote

    return await _req(HttpMethod.GET, f"/api/v1/training_runs/by_path?path={quote(tinker_path)}")


@tool(
    description="List your Tinker sessions",
    tags=["session", "list", "read"],
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_sessions(limit: int = 20, offset: int = 0) -> TinkerResult:
    """List your Tinker sessions.

    Args:
        limit: Maximum sessions to return
        offset: Pagination offset

    Returns:
        TinkerResult with sessions list

    """
    return await _req(HttpMethod.GET, f"/api/v1/sessions?limit={limit}&offset={offset}")


@tool(description="Get session details", tags=["session", "read"], annotations=ToolAnnotations(readOnlyHint=True))
async def get_session(session_id: str) -> TinkerResult:
    """Get session details.

    Args:
        session_id: Session ID

    Returns:
        TinkerResult with session info

    """
    return await _req(HttpMethod.GET, f"/api/v1/sessions/{session_id}")


@tool(
    description="Get sampler details", tags=["sampling", "info", "read"], annotations=ToolAnnotations(readOnlyHint=True)
)
async def get_sampler(sampler_id: str) -> TinkerResult:
    """Get sampler details.

    Args:
        sampler_id: Sampler ID

    Returns:
        TinkerResult with sampler info

    """
    return await _req(HttpMethod.GET, f"/api/v1/samplers/{sampler_id}")


session_tools = [
    list_training_runs,
    get_training_run,
    get_training_run_by_path,
    list_sessions,
    get_session,
    get_sampler,
]
