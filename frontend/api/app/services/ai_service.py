"""AI Analysis service using Pydantic AI + Gemini."""

from __future__ import annotations

import os
from typing import Any, AsyncIterator, Optional

from ..config import settings
from ..models.schemas import HealthReport, HealthReportItem
from ..utils import cache, get_logger

logger = get_logger("services.ai")


def _get_gemini_available() -> bool:
    """Check if Gemini API is configured."""
    return bool(settings.gemini_api_key)


async def generate_analysis(
    repo_id: str,
    config: dict[str, Any],
    metadata: dict[str, Any],
    model_card: Optional[str] = None,
) -> dict[str, str]:
    """Generate comprehensive AI analysis of a model.

    Returns a dictionary with sections:
    - overview, architecture, training_objective, suitable_tasks,
    - strengths, weaknesses, memory_usage, inference_speed,
    - expected_performance, potential_limitations, educational_notes
    """
    cache_key = f"analysis:{repo_id}"
    cached = cache.get(cache_key)
    if cached:
        return cached

    if not _get_gemini_available():
        return {
            "overview": "AI analysis requires a Gemini API key. Set GEMINI_API_KEY in your .env file.",
            "architecture": "",
            "training_objective": "",
            "suitable_tasks": "",
            "strengths": "",
            "weaknesses": "",
            "memory_usage": "",
            "inference_speed": "",
            "expected_performance": "",
            "potential_limitations": "",
            "educational_notes": "",
        }

    try:
        os.environ["GOOGLE_API_KEY"] = settings.gemini_api_key
        from pydantic import BaseModel
        from pydantic_ai import Agent

        class AnalysisReport(BaseModel):
            overview: str
            architecture: str
            training_objective: str
            suitable_tasks: str
            strengths: str
            weaknesses: str
            memory_usage: str
            inference_speed: str
            expected_performance: str
            potential_limitations: str
            educational_notes: str

        # Truncate model card to avoid token limits
        card_excerpt = ""
        if model_card:
            card_excerpt = model_card[:3000]

        prompt = f"""Analyze this HuggingFace model and provide a structured technical report.

Model: {repo_id}
Config: {_safe_json_str(config)}
Metadata: {_safe_json_str(metadata)}
Model Card Excerpt: {card_excerpt}

Instructions:
- Base all analysis on the provided config and metadata
- Clearly distinguish inferred observations from documented facts
- Be technically precise but accessible
- For each section, provide substantive analysis (2-4 sentences minimum)
- Do NOT hallucinate capabilities not supported by the config"""

        agent = Agent(
            f"google:{settings.gemini_model}",
            output_type=AnalysisReport,
            system_prompt="You are an ML expert analyzing transformer model architectures. Provide accurate, technically rigorous analysis based on model configurations.",
            retries=3,
        )

        result = await agent.run(prompt)
        analysis = result.data.model_dump()

        cache.set(cache_key, analysis)
        return analysis

    except Exception as e:
        logger.error(f"AI analysis failed for {repo_id}: {e}")
        return {
            "overview": f"Analysis could not be generated: {str(e)}",
            "architecture": "",
            "training_objective": "",
            "suitable_tasks": "",
            "strengths": "",
            "weaknesses": "",
            "memory_usage": "",
            "inference_speed": "",
            "expected_performance": "",
            "potential_limitations": "",
            "educational_notes": "",
        }


async def explain_component(
    component: str,
    level: str = "intermediate",
    context: Optional[dict[str, Any]] = None,
) -> str:
    """Explain a specific architecture component at the given difficulty level."""
    if not _get_gemini_available():
        return "Component explanation requires a Gemini API key."

    try:
        os.environ["GOOGLE_API_KEY"] = settings.gemini_api_key
        from pydantic_ai import Agent

        level_instructions = {
            "beginner": "Explain like I'm new to machine learning. Use analogies and simple language. Avoid jargon.",
            "intermediate": "Explain for someone with basic ML knowledge. Include technical details but stay accessible.",
            "expert": "Provide a deep technical explanation with mathematical details and implementation nuances.",
            "research": "Explain at research paper level. Include references to original papers, mathematical formulations, and state-of-the-art comparisons.",
        }

        context_str = ""
        if context:
            context_str = f"\nModel context: {_safe_json_str(context)}"

        prompt = f"""Explain this ML/transformer component: {component}

Level: {level}
Instructions: {level_instructions.get(level, level_instructions['intermediate'])}
{context_str}

Provide a clear, accurate explanation. Include:
- What it does
- Why it's used
- How it works
- Key benefits and trade-offs"""

        agent = Agent(
            f"google:{settings.gemini_model}",
            output_type=str,
            system_prompt="You are an expert ML educator. Provide clear, accurate explanations of ML concepts.",
            retries=3,
        )

        result = await agent.run(prompt)
        return result.data

    except Exception as e:
        logger.error(f"Explain component failed: {e}")
        return f"Could not generate explanation: {str(e)}"


async def copilot_respond(
    messages: list[dict[str, str]],
    config: Optional[dict[str, Any]] = None,
    repo_id: str = "",
) -> AsyncIterator[str]:
    """Stream copilot responses. Yields text chunks."""
    if not _get_gemini_available():
        yield "The AI Copilot requires a Gemini API key. Set GEMINI_API_KEY in your .env file."
        return

    try:
        os.environ["GOOGLE_API_KEY"] = settings.gemini_api_key
        from pydantic_ai import Agent

        context_str = ""
        if config:
            context_str = f"\nModel: {repo_id}\nConfig: {_safe_json_str(config)}"

        # Build conversation
        user_msg = messages[-1]["content"] if messages else ""

        prompt = f"""{user_msg}
{context_str}

Answer based on the model configuration provided. Be helpful, accurate, and concise."""

        agent = Agent(
            f"google:{settings.gemini_model}",
            output_type=str,
            system_prompt=f"You are an AI copilot helping users understand HuggingFace model '{repo_id}'. Use the model config as context for all answers. Be technically accurate.",
            retries=3,
        )

        result = await agent.run(prompt)
        # For now, yield the full response (streaming can be added later)
        yield result.data

    except Exception as e:
        logger.error(f"Copilot error: {e}")
        yield f"Error: {str(e)}"


def generate_health_report(config: dict[str, Any], features: list[str]) -> HealthReport:
    """Generate architecture health checklist based on config."""
    items: list[HealthReportItem] = []
    score = 0
    max_score = 0

    model_type = config.get("model_type", "").lower()

    # Architecture type detection
    checks = [
        {
            "name": "Architecture Type Identified",
            "check": bool(model_type),
            "desc": f"Model type: {model_type}" if model_type else "Could not identify model type",
            "importance": "high",
            "points": 10,
        },
        {
            "name": "Rotary Position Embeddings",
            "check": any("RoPE" in f for f in features),
            "desc": "RoPE enables better length generalization than learned positional embeddings",
            "importance": "high",
            "points": 10,
        },
        {
            "name": "RMSNorm",
            "check": any("RMSNorm" in f for f in features),
            "desc": "RMSNorm is more efficient than LayerNorm and is standard in modern architectures",
            "importance": "medium",
            "points": 8,
        },
        {
            "name": "Grouped Query Attention",
            "check": any("GQA" in f or "MQA" in f for f in features),
            "desc": "GQA/MQA reduces KV cache memory during inference",
            "importance": "high",
            "points": 10,
        },
        {
            "name": "Flash Attention Compatible",
            "check": any("Flash" in f for f in features),
            "desc": "Flash Attention provides significant inference speed improvements",
            "importance": "high",
            "points": 10,
        },
        {
            "name": "Long Context Support",
            "check": any("Long Context" in f for f in features),
            "desc": "Model supports context windows of 32K+ tokens",
            "importance": "medium",
            "points": 8,
        },
        {
            "name": "Weight Tying",
            "check": config.get("tie_word_embeddings", False),
            "desc": "Sharing embedding weights reduces model size",
            "importance": "low",
            "points": 5,
        },
        {
            "name": "Efficient Activation",
            "check": any("SwiGLU" in f for f in features),
            "desc": "SwiGLU activation outperforms standard GELU/ReLU",
            "importance": "medium",
            "points": 8,
        },
        {
            "name": "Sliding Window Attention",
            "check": any("Sliding" in f for f in features),
            "desc": "Sliding window enables efficient long-sequence processing",
            "importance": "medium",
            "points": 7,
        },
        {
            "name": "BFloat16 Support",
            "check": config.get("torch_dtype") in ("bfloat16", "bf16"),
            "desc": "BFloat16 provides good training stability with reduced memory",
            "importance": "medium",
            "points": 7,
        },
    ]

    for check in checks:
        max_score += check["points"]
        if check["check"]:
            score += check["points"]
        items.append(HealthReportItem(
            name=check["name"],
            status=check["check"],
            description=check["desc"],
            importance=check["importance"],
        ))

    pct = int((score / max_score) * 100) if max_score > 0 else 0

    return HealthReport(
        items=items,
        score=pct,
        summary=f"Architecture health score: {pct}/100. {'Modern, well-optimized architecture.' if pct >= 70 else 'Some modern optimizations are missing.'}",
    )


def _safe_json_str(data: Any, max_len: int = 4000) -> str:
    """Convert data to JSON string, truncating if needed."""
    import json
    try:
        s = json.dumps(data, indent=2, default=str)
        if len(s) > max_len:
            return s[:max_len] + "\n... (truncated)"
        return s
    except Exception:
        return str(data)[:max_len]
