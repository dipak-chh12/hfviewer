"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from .architecture import ArchitectureGraph


class ModelMetadata(BaseModel):
    """Model metadata from HuggingFace Hub."""
    repo_id: str
    model_name: str
    author: str = ""
    pipeline_tag: Optional[str] = None
    tags: list[str] = []
    library_name: Optional[str] = None
    license: Optional[str] = None
    downloads: int = 0
    likes: int = 0
    created_at: Optional[str] = None
    last_modified: Optional[str] = None
    model_card: Optional[str] = None
    languages: list[str] = []
    datasets: list[str] = []
    base_model: Optional[str] = None
    model_size: Optional[str] = None
    safetensors_params: Optional[dict[str, Any]] = None


class ConfigParameter(BaseModel):
    """An annotated configuration parameter."""
    name: str
    value: Any
    description: str = ""
    importance: int = Field(default=3, ge=1, le=5)
    impact: str = ""
    category: str = "General"
    is_default: bool = False


class AnnotatedConfig(BaseModel):
    """Config with human-readable annotations for each field."""
    raw_config: dict[str, Any]
    parameters: list[ConfigParameter]
    model_type: str = ""
    architecture_class: str = ""


class ModelResponse(BaseModel):
    """Full model analysis response."""
    metadata: ModelMetadata
    config: AnnotatedConfig
    architecture: ArchitectureGraph


class ArchitectureResponse(BaseModel):
    """Architecture graph response."""
    architecture: ArchitectureGraph


class ConfigResponse(BaseModel):
    """Annotated config response."""
    config: AnnotatedConfig


class HealthReportItem(BaseModel):
    """A single item in the architecture health report."""
    name: str
    status: bool
    description: str = ""
    importance: str = "medium"  # low, medium, high


class HealthReport(BaseModel):
    """Architecture health checklist."""
    items: list[HealthReportItem]
    score: int = Field(default=0, ge=0, le=100)
    summary: str = ""


class HardwareEstimate(BaseModel):
    """Hardware requirements estimation."""
    total_parameters: int = 0
    fp32_memory_gb: float = 0.0
    fp16_memory_gb: float = 0.0
    int8_memory_gb: float = 0.0
    int4_memory_gb: float = 0.0
    estimated_cpu_ram_gb: float = 0.0
    estimated_disk_gb: float = 0.0
    recommended_gpus: list[dict[str, Any]] = []
    estimated_tokens_per_sec: dict[str, float] = {}


class ComparisonRequest(BaseModel):
    """Request to compare two models."""
    model_a: str
    model_b: str


class ComparisonResponse(BaseModel):
    """Model comparison result."""
    model_a: ModelResponse
    model_b: ModelResponse
    differences: list[dict[str, Any]] = []
    ai_summary: str = ""


class CopilotMessage(BaseModel):
    """Copilot chat message."""
    role: str = "user"
    content: str


class CopilotRequest(BaseModel):
    """Copilot request."""
    repo_id: str
    messages: list[CopilotMessage]
    config: Optional[dict[str, Any]] = None


class ExplainRequest(BaseModel):
    """Request to explain a component."""
    component: str
    level: str = "intermediate"  # beginner, intermediate, expert, research
    context: Optional[dict[str, Any]] = None


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: str = ""
    status_code: int = 500
