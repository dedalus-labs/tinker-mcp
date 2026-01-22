# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Model information and renderer tools.

Query model metadata, get recommended renderers, and list available models.
"""

from dedalus_mcp import tool
from dedalus_mcp.types import ToolAnnotations

from tinker_mcp.models import Architecture, ModelSize, TrainingType, get_model, get_renderers, list_models
from tinker_mcp.tinker_types import ModelAttributesResult, RendererResult

from .._common import TinkerResult


@tool(
    description="Get chat template for model. CRITICAL: wrong renderer degrades performance.",
    tags=["model", "rendering", "read", "chat", "template", "guidance"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def get_recommended_renderer(model_name: str) -> TinkerResult:
    """Get the recommended renderer (chat template) for a model.

    Different models expect different conversation formats. Using the wrong
    renderer can significantly degrade performance.

    Args:
        model_name: Model identifier

    Returns:
        TinkerResult with primary renderer and alternatives

    """
    spec = get_model(model_name)
    if spec:
        renderers = spec.renderers
        return TinkerResult(
            success=True,
            data=RendererResult(
                model_name=model_name,
                recommended=renderers[0] if renderers else "role_colon",
                alternatives=renderers[1:] if len(renderers) > 1 else [],
                note="Use 'role_colon' for base models, model-specific renderers for instruct models",
            ),
        )
    return TinkerResult(
        success=False, error=f"Unknown model: {model_name}. Use list_available_models to see supported models."
    )


@tool(
    description="Get model metadata: size, MoE/dense, training type, vision. Helps choose model.",
    tags=["model", "info", "read", "metadata", "architecture"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def get_model_attributes(model_name: str) -> TinkerResult:
    """Get attributes for a supported Tinker model.

    Args:
        model_name: Model identifier

    Returns:
        TinkerResult with organization, size, training type, architecture flags

    """
    spec = get_model(model_name)
    if spec:
        org = model_name.split("/")[0] if "/" in model_name else "unknown"
        return TinkerResult(
            success=True,
            data=ModelAttributesResult(
                model_name=model_name,
                organization=org,
                size=spec.size.value,
                is_chat=spec.training_type in (TrainingType.INSTRUCTION, TrainingType.HYBRID),
                is_base=spec.training_type == TrainingType.BASE,
                is_vl=spec.training_type == TrainingType.VISION,
                is_moe=spec.architecture == Architecture.MOE,
                recommended_renderer=spec.renderers[0] if spec.renderers else "role_colon",
            ),
        )

    # Fallback: parse from model name for unknown models
    try:
        if "/" not in model_name:
            return TinkerResult(success=False, error="Model name must be in format 'org/model'")

        org, model_id = model_name.split("/", 1)

        is_instruct = "Instruct" in model_id or "instruct" in model_id
        is_chat = is_instruct or model_id.endswith(("-Chat", "-chat"))
        is_base = "Base" in model_id or "base" in model_id
        is_vl = "VL" in model_id or "vl" in model_id
        is_moe = any(x in model_id for x in ["A22B", "A3B", "MoE", "-A"])

        # Extract size from name
        size = "unknown"
        for pattern in ["235B", "120b", "72B", "70B", "32B", "30B", "20b", "14B", "8B", "7B", "4B", "3B", "1B"]:
            if pattern.lower() in model_id.lower():
                size = pattern
                break

        return TinkerResult(
            success=True,
            data=ModelAttributesResult(
                model_name=model_name,
                organization=org,
                size=size,
                is_chat=is_chat and not is_base,
                is_base=is_base,
                is_vl=is_vl,
                is_moe=is_moe,
                recommended_renderer=get_renderers(model_name)[0],
            ),
        )
    except Exception as e:
        return TinkerResult(success=False, error=str(e))


@tool(
    description="List all available Tinker models with optional filtering by type/architecture/size.",
    tags=["model", "list", "read", "discovery"],
    annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True),
)
async def list_available_models(
    training_type: str | None = None, architecture: str | None = None, size: str | None = None
) -> TinkerResult:
    """List available models with optional filtering.

    Args:
        training_type: Filter by type (base, instruction, reasoning, hybrid, vision)
        architecture: Filter by architecture (dense, moe)
        size: Filter by size (compact, small, medium, large)

    Returns:
        TinkerResult with list of model specs

    """
    try:
        tt = TrainingType(training_type) if training_type else None
        arch = Architecture(architecture) if architecture else None
        sz = ModelSize(size) if size else None

        models = list_models(training_type=tt, architecture=arch, size=sz)

        return TinkerResult(
            success=True,
            data={
                "models": [
                    {
                        "name": m.name,
                        "training_type": m.training_type.value,
                        "architecture": m.architecture.value,
                        "size": m.size.value,
                        "recommended_renderer": m.renderers[0] if m.renderers else "role_colon",
                    }
                    for m in models
                ],
                "total": len(models),
                "filters": {"training_type": training_type, "architecture": architecture, "size": size},
            },
        )
    except ValueError as e:
        valid_types = [t.value for t in TrainingType]
        valid_archs = [a.value for a in Architecture]
        valid_sizes = [s.value for s in ModelSize]
        return TinkerResult(
            success=False,
            error=f"Invalid filter value: {e}. Valid training_types: {valid_types}, "
            f"architectures: {valid_archs}, sizes: {valid_sizes}",
        )
