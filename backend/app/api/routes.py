"""API routes for model analysis."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Header
from fastapi.responses import StreamingResponse

from ..models.schemas import (
    AnnotatedConfig,
    ComparisonRequest,
    CopilotRequest,
    ExplainRequest,
    HardwareEstimate,
    HealthReport,
    ModelResponse,
)
from ..models.architecture import ArchitectureGraph
from ..services.ai_service import (
    copilot_respond,
    explain_component,
    generate_analysis,
    generate_health_report,
)
from ..services.hardware import estimate_hardware
from ..services.huggingface import hf_service
from ..services.parser import parser
from ..utils import get_logger

logger = get_logger("api.routes")

router = APIRouter(prefix="/api", tags=["models"])



@router.get("/models/{repo_id:path}/architecture", response_model=ArchitectureGraph)
async def get_architecture(repo_id: str, x_hf_token: str | None = Header(None)):
    """Get architecture graph only."""
    try:
        config = await hf_service.get_model_config(repo_id, token=x_hf_token)
        return parser.parse_architecture(config)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error parsing architecture for {repo_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{repo_id:path}/config", response_model=AnnotatedConfig)
async def get_config(repo_id: str, x_hf_token: str | None = Header(None)):
    """Get annotated config."""
    try:
        config = await hf_service.get_model_config(repo_id, token=x_hf_token)
        return parser.annotate_config(config)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting config for {repo_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{repo_id:path}/analysis")
async def get_analysis(repo_id: str, x_hf_token: str | None = Header(None)):
    """Get AI-generated analysis report."""
    try:
        metadata = await hf_service.get_model_metadata(repo_id, token=x_hf_token)
        config = await hf_service.get_model_config(repo_id, token=x_hf_token)
        model_card = await hf_service.get_model_card(repo_id, token=x_hf_token)

        analysis = await generate_analysis(
            repo_id=repo_id,
            config=config,
            metadata=metadata.model_dump(),
            model_card=model_card,
        )
        return analysis

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error generating analysis for {repo_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{repo_id:path}/health-report", response_model=HealthReport)
async def get_health_report(repo_id: str, x_hf_token: str | None = Header(None)):
    """Get architecture health checklist."""
    try:
        config = await hf_service.get_model_config(repo_id, token=x_hf_token)
        architecture = parser.parse_architecture(config)
        return generate_health_report(config, architecture.features)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{repo_id:path}/hardware", response_model=HardwareEstimate)
async def get_hardware(repo_id: str, x_hf_token: str | None = Header(None)):
    """Get hardware requirements estimation."""
    try:
        config = await hf_service.get_model_config(repo_id, token=x_hf_token)
        architecture = parser.parse_architecture(config)
        return estimate_hardware(config, architecture.total_parameters)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/explain")
async def post_explain(request: ExplainRequest):
    """Explain a specific component."""
    try:
        explanation = await explain_component(
            component=request.component,
            level=request.level,
            context=request.context,
        )
        return {"explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/copilot")
async def post_copilot(request: CopilotRequest):
    """Copilot chat (non-streaming for simplicity; SSE can be added)."""
    try:
        response_parts = []
        async for chunk in copilot_respond(
            messages=[m.model_dump() for m in request.messages],
            config=request.config,
            repo_id=request.repo_id,
        ):
            response_parts.append(chunk)

        return {"response": "".join(response_parts)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/compare")
async def post_compare(request: ComparisonRequest, x_hf_token: str | None = Header(None)):
    """Compare two models."""
    try:
        # Fetch both models
        meta_a = await hf_service.get_model_metadata(request.model_a, token=x_hf_token)
        config_a = await hf_service.get_model_config(request.model_a, token=x_hf_token)
        arch_a = parser.parse_architecture(config_a)
        annot_a = parser.annotate_config(config_a)

        meta_b = await hf_service.get_model_metadata(request.model_b, token=x_hf_token)
        config_b = await hf_service.get_model_config(request.model_b, token=x_hf_token)
        arch_b = parser.parse_architecture(config_b)
        annot_b = parser.annotate_config(config_b)

        # Compute differences
        differences = _compute_differences(config_a, config_b)

        return {
            "model_a": ModelResponse(
                metadata=meta_a, config=annot_a, architecture=arch_a
            ).model_dump(),
            "model_b": ModelResponse(
                metadata=meta_b, config=annot_b, architecture=arch_b
            ).model_dump(),
            "differences": differences,
        }

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Comparison error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{repo_id:path}", response_model=ModelResponse)
async def get_model(repo_id: str, x_hf_token: str | None = Header(None)):
    """Fetch complete model data: metadata + config + architecture graph."""
    try:
        logger.info(f"GET /models/{repo_id}")

        # Fetch metadata and config in parallel (conceptually)
        metadata = await hf_service.get_model_metadata(repo_id, token=x_hf_token)
        config = await hf_service.get_model_config(repo_id, token=x_hf_token)

        # Parse architecture
        architecture = parser.parse_architecture(config)
        annotated_config = parser.annotate_config(config)

        return ModelResponse(
            metadata=metadata,
            config=annotated_config,
            architecture=architecture,
        )

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error fetching model {repo_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


def _compute_differences(config_a: dict, config_b: dict) -> list[dict]:
    """Compute key differences between two configs."""
    diffs = []
    important_keys = [
        "hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "intermediate_size", "vocab_size",
        "max_position_embeddings", "hidden_act", "model_type",
        "tie_word_embeddings", "torch_dtype",
        # GPT-2 equivalents
        "n_embd", "n_layer", "n_head",
        # T5 equivalents
        "d_model", "num_layers", "num_heads",
    ]

    all_keys = set(list(config_a.keys()) + list(config_b.keys()))
    for key in all_keys:
        if key.startswith("_") or key in ("transformers_version", "auto_map"):
            continue
        val_a = config_a.get(key)
        val_b = config_b.get(key)
        if val_a != val_b:
            diffs.append({
                "field": key,
                "model_a": val_a,
                "model_b": val_b,
                "is_important": key in important_keys,
            })

    # Sort: important first
    diffs.sort(key=lambda d: (not d["is_important"], d["field"]))
    return diffs
