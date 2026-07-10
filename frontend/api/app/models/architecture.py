"""Architecture graph node and edge type definitions."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class NodeType(str, Enum):
    """Types of architecture nodes."""
    EMBEDDING = "embedding"
    TRANSFORMER_STACK = "transformer_stack"
    ATTENTION = "attention"
    FEED_FORWARD = "feed_forward"
    NORMALIZATION = "normalization"
    OUTPUT_HEAD = "output_head"
    POSITIONAL_ENCODING = "positional_encoding"
    DROPOUT = "dropout"
    ACTIVATION = "activation"
    ENCODER = "encoder"
    DECODER = "decoder"
    CROSS_ATTENTION = "cross_attention"
    POOLER = "pooler"
    PROJECTION = "projection"
    CONVOLUTION = "convolution"
    PATCH_EMBEDDING = "patch_embedding"
    CLASSIFIER = "classifier"
    GENERIC = "generic"


class ArchitectureFamily(str, Enum):
    """Known architecture families."""
    LLAMA = "llama"
    GPT2 = "gpt2"
    GPT_NEO = "gpt_neo"
    GPT_NEOX = "gpt_neox"
    BERT = "bert"
    ROBERTA = "roberta"
    T5 = "t5"
    BART = "bart"
    VIT = "vit"
    CLIP = "clip"
    WHISPER = "whisper"
    STABLE_DIFFUSION = "stable_diffusion"
    MISTRAL = "mistral"
    MIXTRAL = "mixtral"
    PHI = "phi"
    GEMMA = "gemma"
    QWEN = "qwen2"
    FALCON = "falcon"
    MPT = "mpt"
    OPT = "opt"
    BLOOM = "bloom"
    STARCODER = "starcoder2"
    DBRX = "dbrx"
    COMMAND_R = "cohere"
    TABFM = "tabfm"
    UNKNOWN = "unknown"


class ArchitectureType(str, Enum):
    """High-level architecture category."""
    DECODER_ONLY = "decoder_only"
    ENCODER_ONLY = "encoder_only"
    ENCODER_DECODER = "encoder_decoder"
    VISION = "vision"
    MULTIMODAL = "multimodal"
    AUDIO = "audio"
    DIFFUSION = "diffusion"
    UNKNOWN = "unknown"


class NodeParameter(BaseModel):
    """A single parameter within a node."""
    name: str
    value: Any
    description: str = ""
    importance: int = Field(default=3, ge=1, le=5)
    impact: str = ""
    category: str = ""


class ArchitectureNode(BaseModel):
    """A node in the architecture graph."""
    id: str
    type: NodeType
    label: str
    description: str = ""
    parameters: list[NodeParameter] = []
    children: list[str] = []  # IDs of child nodes
    parent: Optional[str] = None  # ID of parent node
    is_repeated: bool = False
    repeat_count: int = 1
    is_collapsible: bool = False
    is_collapsed: bool = False
    position: Optional[dict[str, float]] = None  # {x, y}
    style: Optional[dict[str, Any]] = None
    metadata: dict[str, Any] = {}


class ArchitectureEdge(BaseModel):
    """An edge connecting two nodes."""
    id: str
    source: str
    target: str
    label: str = ""
    animated: bool = False
    style: Optional[dict[str, Any]] = None
    edge_type: str = "default"


class ArchitectureGraph(BaseModel):
    """Complete architecture graph representation."""
    nodes: list[ArchitectureNode]
    edges: list[ArchitectureEdge]
    architecture_family: ArchitectureFamily = ArchitectureFamily.UNKNOWN
    architecture_type: ArchitectureType = ArchitectureType.UNKNOWN
    total_parameters: Optional[int] = None
    summary: str = ""
    features: list[str] = []  # e.g., ["RoPE", "GQA", "RMSNorm", "SwiGLU"]
