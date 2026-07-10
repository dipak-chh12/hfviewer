"""Architecture parser service.

Converts HuggingFace model config.json files into interactive architecture graphs.
Supports 15+ model families via a registry pattern.
"""

from __future__ import annotations

from typing import Any, Optional

from ..models.architecture import (
    ArchitectureEdge,
    ArchitectureFamily,
    ArchitectureGraph,
    ArchitectureNode,
    ArchitectureType,
    NodeParameter,
    NodeType,
)
from ..models.schemas import AnnotatedConfig, ConfigParameter
from ..utils import get_logger

logger = get_logger("services.parser")

# ---------------------------------------------------------
# Config field descriptions & annotations
# ---------------------------------------------------------

CONFIG_ANNOTATIONS: dict[str, dict[str, Any]] = {
    "hidden_size": {
        "description": "Dimension of the hidden representations (token embeddings).",
        "importance": 5,
        "impact": "Higher hidden size increases model capacity and expressiveness, but requires more GPU memory and compute.",
        "category": "Model Architecture",
    },
    "num_hidden_layers": {
        "description": "Number of transformer layers (blocks) in the model.",
        "importance": 5,
        "impact": "More layers allow the model to learn more complex patterns. Each layer adds to memory and inference time.",
        "category": "Model Architecture",
    },
    "num_attention_heads": {
        "description": "Number of parallel attention heads in each layer.",
        "importance": 5,
        "impact": "More heads allow the model to attend to different representation subspaces simultaneously.",
        "category": "Attention",
    },
    "num_key_value_heads": {
        "description": "Number of key-value heads for Grouped Query Attention (GQA).",
        "importance": 4,
        "impact": "Fewer KV heads than query heads reduces memory usage during inference with minimal quality loss.",
        "category": "Attention",
    },
    "intermediate_size": {
        "description": "Dimension of the feed-forward network's hidden layer.",
        "importance": 4,
        "impact": "Larger intermediate size increases the network's capacity for non-linear transformations.",
        "category": "Feed Forward",
    },
    "vocab_size": {
        "description": "Total number of unique tokens in the vocabulary.",
        "importance": 4,
        "impact": "Larger vocabulary covers more tokens but increases embedding layer size and memory.",
        "category": "Tokenizer",
    },
    "max_position_embeddings": {
        "description": "Maximum sequence length (context window) the model supports.",
        "importance": 5,
        "impact": "Determines how much text the model can process at once. Longer context requires quadratically more memory with standard attention.",
        "category": "Positional Encoding",
    },
    "hidden_act": {
        "description": "Activation function used in the feed-forward layers.",
        "importance": 3,
        "impact": "SiLU/SwiGLU activations generally outperform ReLU/GELU for modern LLMs.",
        "category": "Feed Forward",
    },
    "rms_norm_eps": {
        "description": "Epsilon value for RMS normalization numerical stability.",
        "importance": 2,
        "impact": "Small value prevents division by zero. Rarely needs tuning.",
        "category": "Normalization",
    },
    "rope_theta": {
        "description": "Base frequency for Rotary Position Embeddings (RoPE).",
        "importance": 3,
        "impact": "Higher theta values improve long-context extrapolation. 500000 is common for 128K+ context.",
        "category": "Positional Encoding",
    },
    "rope_scaling": {
        "description": "Configuration for RoPE scaling to extend context length.",
        "importance": 3,
        "impact": "Enables the model to handle sequences longer than its original training length.",
        "category": "Positional Encoding",
    },
    "attention_dropout": {
        "description": "Dropout rate applied to attention weights during training.",
        "importance": 2,
        "impact": "Helps prevent overfitting. Usually 0.0 for inference-only models.",
        "category": "Attention",
    },
    "hidden_dropout_prob": {
        "description": "Dropout rate applied to hidden states.",
        "importance": 2,
        "impact": "Regularization during training. Not used during inference.",
        "category": "Training",
    },
    "initializer_range": {
        "description": "Standard deviation for weight initialization.",
        "importance": 1,
        "impact": "Affects training stability. Rarely changed post-training.",
        "category": "Training",
    },
    "use_cache": {
        "description": "Whether to use key-value cache for faster autoregressive generation.",
        "importance": 3,
        "impact": "KV cache dramatically speeds up token generation but uses more memory.",
        "category": "Generation",
    },
    "tie_word_embeddings": {
        "description": "Whether input and output embeddings share the same weight matrix.",
        "importance": 3,
        "impact": "Weight tying reduces model size and can improve training efficiency.",
        "category": "Model Architecture",
    },
    "torch_dtype": {
        "description": "Default tensor data type (precision) for the model.",
        "importance": 3,
        "impact": "bfloat16 is preferred for training stability; float16 for inference speed.",
        "category": "Performance",
    },
    "attention_bias": {
        "description": "Whether attention layers use bias terms.",
        "importance": 2,
        "impact": "No bias (false) is the modern trend, reducing parameters slightly.",
        "category": "Attention",
    },
    "mlp_bias": {
        "description": "Whether MLP/feed-forward layers use bias terms.",
        "importance": 2,
        "impact": "No bias reduces parameters and can be more stable for large models.",
        "category": "Feed Forward",
    },
    "head_dim": {
        "description": "Dimension of each attention head.",
        "importance": 3,
        "impact": "Usually hidden_size / num_attention_heads. Affects attention computation.",
        "category": "Attention",
    },
    # BERT / Encoder specific
    "type_vocab_size": {
        "description": "Number of token type IDs (segment embeddings).",
        "importance": 2,
        "impact": "Enables sentence-pair tasks. Usually 2 for BERT-style models.",
        "category": "Tokenizer",
    },
    "num_labels": {
        "description": "Number of output labels for classification.",
        "importance": 3,
        "impact": "Defines the output dimension for classification heads.",
        "category": "Task",
    },
    # Vision specific
    "image_size": {
        "description": "Input image resolution (height/width in pixels).",
        "importance": 4,
        "impact": "Larger image size captures more detail but increases compute quadratically.",
        "category": "Vision",
    },
    "patch_size": {
        "description": "Size of image patches for the vision transformer.",
        "importance": 4,
        "impact": "Smaller patches = more tokens = better detail but slower inference.",
        "category": "Vision",
    },
    "num_channels": {
        "description": "Number of input image channels (3 for RGB).",
        "importance": 2,
        "impact": "Standard RGB uses 3 channels.",
        "category": "Vision",
    },
    # T5 / Encoder-Decoder specific
    "d_model": {
        "description": "Dimension of the model's hidden representations.",
        "importance": 5,
        "impact": "Equivalent to hidden_size in other architectures.",
        "category": "Model Architecture",
    },
    "d_ff": {
        "description": "Dimension of the feed-forward network.",
        "importance": 4,
        "impact": "Equivalent to intermediate_size in other architectures.",
        "category": "Feed Forward",
    },
    "d_kv": {
        "description": "Dimension of key and value projections per head.",
        "importance": 3,
        "impact": "Controls memory usage during attention computation.",
        "category": "Attention",
    },
    "num_layers": {
        "description": "Number of transformer layers.",
        "importance": 5,
        "impact": "Equivalent to num_hidden_layers.",
        "category": "Model Architecture",
    },
    "num_heads": {
        "description": "Number of attention heads.",
        "importance": 5,
        "impact": "Equivalent to num_attention_heads.",
        "category": "Attention",
    },
    "num_decoder_layers": {
        "description": "Number of decoder layers in encoder-decoder models.",
        "importance": 5,
        "impact": "Determines the depth of the decoder stack.",
        "category": "Model Architecture",
    },
    # Whisper / Audio specific
    "encoder_layers": {
        "description": "Number of encoder layers.",
        "importance": 5,
        "impact": "Deeper encoder captures more complex audio patterns.",
        "category": "Encoder",
    },
    "decoder_layers": {
        "description": "Number of decoder layers.",
        "importance": 5,
        "impact": "Deeper decoder improves text generation quality.",
        "category": "Decoder",
    },
    "encoder_attention_heads": {
        "description": "Number of attention heads in the encoder.",
        "importance": 4,
        "impact": "More heads enable richer audio feature extraction.",
        "category": "Encoder",
    },
    "decoder_attention_heads": {
        "description": "Number of attention heads in the decoder.",
        "importance": 4,
        "impact": "More heads enable better text generation.",
        "category": "Decoder",
    },
    # GPT-2 specific
    "n_layer": {
        "description": "Number of transformer layers.",
        "importance": 5,
        "impact": "Equivalent to num_hidden_layers.",
        "category": "Model Architecture",
    },
    "n_head": {
        "description": "Number of attention heads.",
        "importance": 5,
        "impact": "Equivalent to num_attention_heads.",
        "category": "Attention",
    },
    "n_embd": {
        "description": "Embedding dimension.",
        "importance": 5,
        "impact": "Equivalent to hidden_size.",
        "category": "Model Architecture",
    },
    "n_positions": {
        "description": "Maximum sequence length.",
        "importance": 5,
        "impact": "Equivalent to max_position_embeddings.",
        "category": "Positional Encoding",
    },
}


def _get_normalized_field(config: dict, *keys: str, default: Any = None) -> Any:
    """Get the first matching field from config, supporting multiple names."""
    for key in keys:
        if key in config:
            return config[key]
    return default


# ---------------------------------------------------------
# Architecture family detection
# ---------------------------------------------------------

MODEL_TYPE_TO_FAMILY: dict[str, ArchitectureFamily] = {
    "llama": ArchitectureFamily.LLAMA,
    "mistral": ArchitectureFamily.MISTRAL,
    "mixtral": ArchitectureFamily.MIXTRAL,
    "phi": ArchitectureFamily.PHI,
    "phi3": ArchitectureFamily.PHI,
    "phimoe": ArchitectureFamily.PHI,
    "gemma": ArchitectureFamily.GEMMA,
    "gemma2": ArchitectureFamily.GEMMA,
    "qwen2": ArchitectureFamily.QWEN,
    "qwen2_moe": ArchitectureFamily.QWEN,
    "gpt2": ArchitectureFamily.GPT2,
    "gpt_neo": ArchitectureFamily.GPT_NEO,
    "gpt_neox": ArchitectureFamily.GPT_NEOX,
    "bert": ArchitectureFamily.BERT,
    "roberta": ArchitectureFamily.ROBERTA,
    "t5": ArchitectureFamily.T5,
    "bart": ArchitectureFamily.BART,
    "vit": ArchitectureFamily.VIT,
    "clip": ArchitectureFamily.CLIP,
    "clip_vision_model": ArchitectureFamily.CLIP,
    "whisper": ArchitectureFamily.WHISPER,
    "stable_diffusion": ArchitectureFamily.STABLE_DIFFUSION,
    "falcon": ArchitectureFamily.FALCON,
    "mpt": ArchitectureFamily.MPT,
    "opt": ArchitectureFamily.OPT,
    "bloom": ArchitectureFamily.BLOOM,
    "starcoder2": ArchitectureFamily.STARCODER,
    "cohere": ArchitectureFamily.COMMAND_R,
    "dbrx": ArchitectureFamily.DBRX,
    "tabfm": ArchitectureFamily.TABFM,
}

DECODER_ONLY_FAMILIES = {
    ArchitectureFamily.LLAMA, ArchitectureFamily.MISTRAL, ArchitectureFamily.MIXTRAL,
    ArchitectureFamily.PHI, ArchitectureFamily.GEMMA, ArchitectureFamily.QWEN,
    ArchitectureFamily.GPT2, ArchitectureFamily.GPT_NEO, ArchitectureFamily.GPT_NEOX,
    ArchitectureFamily.FALCON, ArchitectureFamily.MPT, ArchitectureFamily.OPT,
    ArchitectureFamily.BLOOM, ArchitectureFamily.STARCODER, ArchitectureFamily.COMMAND_R,
    ArchitectureFamily.DBRX, ArchitectureFamily.TABFM,
}

ENCODER_ONLY_FAMILIES = {
    ArchitectureFamily.BERT, ArchitectureFamily.ROBERTA,
}

ENCODER_DECODER_FAMILIES = {
    ArchitectureFamily.T5, ArchitectureFamily.BART, ArchitectureFamily.WHISPER,
}

VISION_FAMILIES = {
    ArchitectureFamily.VIT, ArchitectureFamily.CLIP,
}


def detect_family(config: dict) -> ArchitectureFamily:
    """Detect architecture family from config."""
    model_type = config.get("model_type", "").lower()
    return MODEL_TYPE_TO_FAMILY.get(model_type, ArchitectureFamily.UNKNOWN)


def detect_architecture_type(family: ArchitectureFamily) -> ArchitectureType:
    """Determine high-level architecture type from family."""
    if family in DECODER_ONLY_FAMILIES:
        return ArchitectureType.DECODER_ONLY
    elif family in ENCODER_ONLY_FAMILIES:
        return ArchitectureType.ENCODER_ONLY
    elif family in ENCODER_DECODER_FAMILIES:
        return ArchitectureType.ENCODER_DECODER
    elif family in VISION_FAMILIES:
        return ArchitectureType.VISION
    return ArchitectureType.UNKNOWN


# ---------------------------------------------------------
# Feature detection
# ---------------------------------------------------------

def detect_features(config: dict) -> list[str]:
    """Detect architectural features from config."""
    features = []

    # Attention type
    num_kv = _get_normalized_field(config, "num_key_value_heads")
    num_heads = _get_normalized_field(config, "num_attention_heads", "n_head", "num_heads")
    if num_kv is not None and num_heads is not None:
        if num_kv == 1:
            features.append("Multi-Query Attention (MQA)")
        elif num_kv < num_heads:
            features.append("Grouped Query Attention (GQA)")
        else:
            features.append("Multi-Head Attention (MHA)")
    elif num_heads:
        features.append("Multi-Head Attention (MHA)")

    # Positional encoding
    if config.get("rope_theta") or config.get("rope_scaling"):
        features.append("Rotary Position Embeddings (RoPE)")
    elif config.get("position_embedding_type") == "rotary":
        features.append("Rotary Position Embeddings (RoPE)")
    elif config.get("alibi"):
        features.append("ALiBi Positional Encoding")

    # Normalization
    model_type = config.get("model_type", "").lower()
    if "rms_norm_eps" in config or model_type in ("llama", "mistral", "gemma", "gemma2", "qwen2", "phi3"):
        features.append("RMSNorm")
    elif "layer_norm_eps" in config or "layer_norm_epsilon" in config:
        features.append("LayerNorm")

    # Activation
    act = _get_normalized_field(config, "hidden_act", "activation_function", "dense_act_fn")
    if act:
        act_name = str(act).lower()
        if "silu" in act_name or "swiglu" in act_name:
            features.append("SwiGLU Activation")
        elif "gelu" in act_name:
            if "new" in act_name or "tanh" in act_name:
                features.append("GELU (tanh approximation)")
            else:
                features.append("GELU Activation")
        elif "relu" in act_name:
            features.append("ReLU Activation")

    # Context length
    max_pos = _get_normalized_field(
        config, "max_position_embeddings", "n_positions",
        "max_seq_len", "max_sequence_length"
    )
    if max_pos and max_pos >= 32768:
        features.append("Long Context")

    # Weight tying
    if config.get("tie_word_embeddings", False):
        features.append("Weight Tying")

    # Sliding window
    if config.get("sliding_window"):
        features.append("Sliding Window Attention")

    # Flash Attention compatibility (heuristic)
    if model_type in ("llama", "mistral", "gemma", "gemma2", "qwen2", "phi3", "falcon"):
        features.append("Flash Attention Compatible")

    return features


# ---------------------------------------------------------
# Graph building
# ---------------------------------------------------------

def _build_decoder_only_graph(config: dict, family: ArchitectureFamily) -> tuple[list[ArchitectureNode], list[ArchitectureEdge]]:
    """Build architecture graph for decoder-only models (GPT, Llama, Mistral, etc.)."""
    nodes: list[ArchitectureNode] = []
    edges: list[ArchitectureEdge] = []

    # Normalize field names across families
    hidden_size = _get_normalized_field(config, "hidden_size", "n_embd", "d_model", default=0)
    num_layers = _get_normalized_field(config, "num_hidden_layers", "n_layer", "num_layers", default=0)
    num_heads = _get_normalized_field(config, "num_attention_heads", "n_head", "num_heads", default=0)
    num_kv_heads = _get_normalized_field(config, "num_key_value_heads", default=num_heads)
    intermediate_size = _get_normalized_field(config, "intermediate_size", "n_inner", "d_ff", default=0)
    vocab_size = config.get("vocab_size", 0)
    max_pos = _get_normalized_field(config, "max_position_embeddings", "n_positions", default=0)
    act_fn = _get_normalized_field(config, "hidden_act", "activation_function", default="silu")
    norm_eps = _get_normalized_field(config, "rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", default=1e-5)
    dropout = _get_normalized_field(config, "attention_dropout", "attn_pdrop", "hidden_dropout_prob", default=0.0)
    head_dim = config.get("head_dim", hidden_size // num_heads if num_heads else 0)

    # Determine normalization type
    has_rms = "rms_norm_eps" in config
    norm_type = "RMSNorm" if has_rms else "LayerNorm"

    # Determine attention type
    if num_kv_heads == 1:
        attn_type = "Multi-Query Attention"
    elif num_kv_heads and num_heads and num_kv_heads < num_heads:
        attn_type = "Grouped Query Attention"
    else:
        attn_type = "Multi-Head Attention"

    # 1. Input Embedding
    nodes.append(ArchitectureNode(
        id="embedding",
        type=NodeType.EMBEDDING,
        label="Token Embedding",
        description=f"Maps {vocab_size:,} tokens to {hidden_size}-dim vectors",
        parameters=[
            NodeParameter(name="Vocabulary Size", value=f"{vocab_size:,}", description="Number of unique tokens", importance=4, category="Embedding"),
            NodeParameter(name="Hidden Dimension", value=f"{hidden_size:,}", description="Embedding vector dimension", importance=5, category="Embedding"),
            NodeParameter(name="Max Positions", value=f"{max_pos:,}", description="Maximum sequence length", importance=5, category="Embedding"),
        ],
        is_collapsible=False,
    ))

    # 2. Positional Encoding (if RoPE or learned)
    pos_type = "Rotary (RoPE)" if config.get("rope_theta") else "Learned"
    pos_params = [
        NodeParameter(name="Type", value=pos_type, description="Position encoding method", importance=4, category="Position"),
        NodeParameter(name="Max Positions", value=f"{max_pos:,}", description="Maximum supported length", importance=5, category="Position"),
    ]
    if config.get("rope_theta"):
        pos_params.append(NodeParameter(name="RoPE Theta", value=config["rope_theta"], description="Base frequency for RoPE", importance=3, category="Position"))
    if config.get("rope_scaling"):
        pos_params.append(NodeParameter(name="RoPE Scaling", value=str(config["rope_scaling"]), description="Scaling configuration", importance=3, category="Position"))

    nodes.append(ArchitectureNode(
        id="positional",
        type=NodeType.POSITIONAL_ENCODING,
        label="Positional Encoding",
        description=f"{pos_type} positional encoding up to {max_pos:,} tokens",
        parameters=pos_params,
        is_collapsible=False,
    ))

    edges.append(ArchitectureEdge(id="e-emb-pos", source="embedding", target="positional", animated=True))

    # 3. Transformer Stack (grouped)
    nodes.append(ArchitectureNode(
        id="transformer_stack",
        type=NodeType.TRANSFORMER_STACK,
        label=f"Transformer Stack",
        description=f"{num_layers} identical decoder layers",
        parameters=[
            NodeParameter(name="Number of Layers", value=num_layers, description="Total transformer blocks", importance=5, category="Architecture"),
            NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", description="Dimension throughout the stack", importance=5, category="Architecture"),
        ],
        is_collapsible=True,
        is_repeated=True,
        repeat_count=num_layers,
        children=["attention", "post_attn_norm", "feed_forward", "post_ffn_norm"],
    ))

    edges.append(ArchitectureEdge(id="e-pos-stack", source="positional", target="transformer_stack", animated=True))

    # 4. Attention Layer (inside stack)
    attn_params = [
        NodeParameter(name="Attention Type", value=attn_type, description="Self-attention mechanism variant", importance=5, category="Attention"),
        NodeParameter(name="Query Heads", value=num_heads, description="Number of query attention heads", importance=5, category="Attention"),
        NodeParameter(name="KV Heads", value=num_kv_heads, description="Number of key-value heads", importance=4, category="Attention"),
        NodeParameter(name="Head Dimension", value=head_dim, description="Dimension per attention head", importance=4, category="Attention"),
        NodeParameter(name="Dropout", value=dropout, description="Attention dropout rate", importance=2, category="Attention"),
    ]
    if config.get("attention_bias") is not None:
        attn_params.append(NodeParameter(name="Bias", value=config["attention_bias"], description="Whether bias is used", importance=2, category="Attention"))
    if config.get("sliding_window"):
        attn_params.append(NodeParameter(name="Sliding Window", value=config["sliding_window"], description="Sliding window size", importance=3, category="Attention"))

    nodes.append(ArchitectureNode(
        id="attention",
        type=NodeType.ATTENTION,
        label=f"{attn_type}",
        description=f"{num_heads} heads, {head_dim}-dim each, {attn_type}",
        parameters=attn_params,
        parent="transformer_stack",
    ))

    edges.append(ArchitectureEdge(id="e-stack-attn", source="transformer_stack", target="attention"))

    # 5. Post-Attention Norm
    nodes.append(ArchitectureNode(
        id="post_attn_norm",
        type=NodeType.NORMALIZATION,
        label=f"Post-Attention {norm_type}",
        description=f"{norm_type} after attention with eps={norm_eps}",
        parameters=[
            NodeParameter(name="Type", value=norm_type, description="Normalization variant", importance=3, category="Normalization"),
            NodeParameter(name="Epsilon", value=norm_eps, description="Numerical stability constant", importance=1, category="Normalization"),
        ],
        parent="transformer_stack",
    ))

    edges.append(ArchitectureEdge(id="e-attn-norm1", source="attention", target="post_attn_norm"))
    edges.append(ArchitectureEdge(id="e-residual-attn", source="transformer_stack", target="post_attn_norm", label="residual", animated=True))

    # 6. Feed Forward Network
    expansion_ratio = round(intermediate_size / hidden_size, 2) if hidden_size else 0
    is_gated = act_fn.lower() in ("silu", "swiglu") or family in (
        ArchitectureFamily.LLAMA, ArchitectureFamily.MISTRAL, ArchitectureFamily.GEMMA,
        ArchitectureFamily.QWEN, ArchitectureFamily.PHI,
    )

    ffn_params = [
        NodeParameter(name="Intermediate Size", value=f"{intermediate_size:,}", description="FFN hidden dimension", importance=4, category="FFN"),
        NodeParameter(name="Activation", value=act_fn, description="Non-linear activation function", importance=3, category="FFN"),
        NodeParameter(name="Expansion Ratio", value=f"{expansion_ratio}x", description="Hidden-to-intermediate ratio", importance=3, category="FFN"),
        NodeParameter(name="Gated MLP", value=is_gated, description="Whether the FFN uses gating", importance=3, category="FFN"),
    ]
    if config.get("mlp_bias") is not None:
        ffn_params.append(NodeParameter(name="Bias", value=config["mlp_bias"], description="Whether FFN uses bias", importance=2, category="FFN"))

    nodes.append(ArchitectureNode(
        id="feed_forward",
        type=NodeType.FEED_FORWARD,
        label="Feed Forward Network",
        description=f"{'Gated ' if is_gated else ''}{act_fn} FFN, {expansion_ratio}x expansion",
        parameters=ffn_params,
        parent="transformer_stack",
    ))

    edges.append(ArchitectureEdge(id="e-norm1-ffn", source="post_attn_norm", target="feed_forward"))

    # 7. Post-FFN Norm
    nodes.append(ArchitectureNode(
        id="post_ffn_norm",
        type=NodeType.NORMALIZATION,
        label=f"Post-FFN {norm_type}",
        description=f"{norm_type} after feed-forward with eps={norm_eps}",
        parameters=[
            NodeParameter(name="Type", value=norm_type, description="Normalization variant", importance=3, category="Normalization"),
            NodeParameter(name="Epsilon", value=norm_eps, description="Numerical stability constant", importance=1, category="Normalization"),
        ],
        parent="transformer_stack",
    ))

    edges.append(ArchitectureEdge(id="e-ffn-norm2", source="feed_forward", target="post_ffn_norm"))
    edges.append(ArchitectureEdge(id="e-residual-ffn", source="post_attn_norm", target="post_ffn_norm", label="residual", animated=True))

    # 8. Final Norm
    nodes.append(ArchitectureNode(
        id="final_norm",
        type=NodeType.NORMALIZATION,
        label=f"Final {norm_type}",
        description=f"Final {norm_type} before output projection",
        parameters=[
            NodeParameter(name="Type", value=norm_type, importance=3, category="Normalization"),
            NodeParameter(name="Epsilon", value=norm_eps, importance=1, category="Normalization"),
        ],
    ))

    edges.append(ArchitectureEdge(id="e-stack-fnorm", source="transformer_stack", target="final_norm", animated=True))

    # 9. Output Head
    tie_weights = config.get("tie_word_embeddings", False)
    nodes.append(ArchitectureNode(
        id="output_head",
        type=NodeType.OUTPUT_HEAD,
        label="LM Head",
        description=f"Linear projection to {vocab_size:,} logits{' (tied weights)' if tie_weights else ''}",
        parameters=[
            NodeParameter(name="Output Dimension", value=f"{vocab_size:,}", description="Vocabulary size", importance=4, category="Output"),
            NodeParameter(name="Weight Tying", value=tie_weights, description="Shares weights with input embedding", importance=3, category="Output"),
        ],
    ))

    edges.append(ArchitectureEdge(id="e-fnorm-out", source="final_norm", target="output_head", animated=True))

    return nodes, edges


def _build_encoder_only_graph(config: dict, family: ArchitectureFamily) -> tuple[list[ArchitectureNode], list[ArchitectureEdge]]:
    """Build architecture graph for encoder-only models (BERT, RoBERTa)."""
    nodes: list[ArchitectureNode] = []
    edges: list[ArchitectureEdge] = []

    hidden_size = config.get("hidden_size", 0)
    num_layers = config.get("num_hidden_layers", 0)
    num_heads = config.get("num_attention_heads", 0)
    intermediate_size = config.get("intermediate_size", 0)
    vocab_size = config.get("vocab_size", 0)
    max_pos = config.get("max_position_embeddings", 0)
    act_fn = config.get("hidden_act", "gelu")
    norm_eps = config.get("layer_norm_eps", 1e-12)
    dropout = config.get("hidden_dropout_prob", 0.1)
    head_dim = hidden_size // num_heads if num_heads else 0

    # 1. Token + Segment + Position Embeddings
    nodes.append(ArchitectureNode(
        id="embedding",
        type=NodeType.EMBEDDING,
        label="Embedding Layer",
        description=f"Token + Position + Segment embeddings → {hidden_size}-dim",
        parameters=[
            NodeParameter(name="Vocabulary Size", value=f"{vocab_size:,}", importance=4, category="Embedding"),
            NodeParameter(name="Hidden Dimension", value=f"{hidden_size:,}", importance=5, category="Embedding"),
            NodeParameter(name="Max Positions", value=f"{max_pos:,}", importance=5, category="Embedding"),
            NodeParameter(name="Type Vocab Size", value=config.get("type_vocab_size", 2), importance=2, category="Embedding"),
            NodeParameter(name="Dropout", value=dropout, importance=2, category="Embedding"),
        ],
    ))

    # 2. Transformer Stack
    nodes.append(ArchitectureNode(
        id="transformer_stack",
        type=NodeType.TRANSFORMER_STACK,
        label="Encoder Stack",
        description=f"{num_layers} encoder layers",
        parameters=[
            NodeParameter(name="Number of Layers", value=num_layers, importance=5, category="Architecture"),
        ],
        is_collapsible=True,
        is_repeated=True,
        repeat_count=num_layers,
        children=["attention", "attention_norm", "feed_forward", "ffn_norm"],
    ))

    edges.append(ArchitectureEdge(id="e-emb-stack", source="embedding", target="transformer_stack", animated=True))

    # 3. Self Attention
    nodes.append(ArchitectureNode(
        id="attention",
        type=NodeType.ATTENTION,
        label="Multi-Head Self-Attention",
        description=f"{num_heads} heads, {head_dim}-dim each",
        parameters=[
            NodeParameter(name="Attention Type", value="Multi-Head Attention", importance=5, category="Attention"),
            NodeParameter(name="Heads", value=num_heads, importance=5, category="Attention"),
            NodeParameter(name="Head Dimension", value=head_dim, importance=4, category="Attention"),
            NodeParameter(name="Dropout", value=config.get("attention_probs_dropout_prob", 0.1), importance=2, category="Attention"),
        ],
        parent="transformer_stack",
    ))

    edges.append(ArchitectureEdge(id="e-stack-attn", source="transformer_stack", target="attention"))

    # 4. LayerNorm after attention
    nodes.append(ArchitectureNode(
        id="attention_norm",
        type=NodeType.NORMALIZATION,
        label="LayerNorm",
        description=f"Post-attention LayerNorm",
        parameters=[
            NodeParameter(name="Epsilon", value=norm_eps, importance=1, category="Normalization"),
        ],
        parent="transformer_stack",
    ))

    edges.append(ArchitectureEdge(id="e-attn-norm", source="attention", target="attention_norm"))
    edges.append(ArchitectureEdge(id="e-residual-attn", source="transformer_stack", target="attention_norm", label="residual", animated=True))

    # 5. Feed Forward
    nodes.append(ArchitectureNode(
        id="feed_forward",
        type=NodeType.FEED_FORWARD,
        label="Feed Forward",
        description=f"{act_fn} FFN, {intermediate_size:,} intermediate",
        parameters=[
            NodeParameter(name="Intermediate Size", value=f"{intermediate_size:,}", importance=4, category="FFN"),
            NodeParameter(name="Activation", value=act_fn, importance=3, category="FFN"),
            NodeParameter(name="Dropout", value=dropout, importance=2, category="FFN"),
        ],
        parent="transformer_stack",
    ))

    edges.append(ArchitectureEdge(id="e-norm-ffn", source="attention_norm", target="feed_forward"))

    # 6. LayerNorm after FFN
    nodes.append(ArchitectureNode(
        id="ffn_norm",
        type=NodeType.NORMALIZATION,
        label="LayerNorm",
        description="Post-FFN LayerNorm",
        parameters=[
            NodeParameter(name="Epsilon", value=norm_eps, importance=1, category="Normalization"),
        ],
        parent="transformer_stack",
    ))

    edges.append(ArchitectureEdge(id="e-ffn-norm", source="feed_forward", target="ffn_norm"))
    edges.append(ArchitectureEdge(id="e-residual-ffn", source="attention_norm", target="ffn_norm", label="residual", animated=True))

    # 7. Pooler
    nodes.append(ArchitectureNode(
        id="pooler",
        type=NodeType.POOLER,
        label="Pooler",
        description="Takes [CLS] token representation for classification",
        parameters=[
            NodeParameter(name="Output Dimension", value=f"{hidden_size:,}", importance=3, category="Output"),
        ],
    ))

    edges.append(ArchitectureEdge(id="e-stack-pooler", source="transformer_stack", target="pooler", animated=True))

    return nodes, edges


def _build_encoder_decoder_graph(config: dict, family: ArchitectureFamily) -> tuple[list[ArchitectureNode], list[ArchitectureEdge]]:
    """Build graph for encoder-decoder models (T5, BART, Whisper)."""
    nodes: list[ArchitectureNode] = []
    edges: list[ArchitectureEdge] = []

    # Normalize fields
    hidden_size = _get_normalized_field(config, "hidden_size", "d_model", default=0)
    enc_layers = _get_normalized_field(config, "num_hidden_layers", "num_layers", "encoder_layers", default=0)
    dec_layers = _get_normalized_field(config, "num_decoder_layers", "decoder_layers", default=enc_layers)
    num_heads = _get_normalized_field(config, "num_attention_heads", "num_heads", "encoder_attention_heads", default=0)
    dec_heads = _get_normalized_field(config, "decoder_attention_heads", default=num_heads)
    ff_size = _get_normalized_field(config, "intermediate_size", "d_ff", "encoder_ffn_dim", default=0)
    vocab_size = config.get("vocab_size", 0)
    act_fn = _get_normalized_field(config, "hidden_act", "activation_function", "dense_act_fn", default="relu")

    # Input
    if family == ArchitectureFamily.WHISPER:
        nodes.append(ArchitectureNode(
            id="input",
            type=NodeType.CONVOLUTION,
            label="Audio Input Conv",
            description="Convolutional feature extractor for audio input",
            parameters=[
                NodeParameter(name="Input Features", value=config.get("num_mel_bins", 80), importance=4, category="Input"),
                NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=5, category="Input"),
            ],
        ))
    else:
        nodes.append(ArchitectureNode(
            id="input",
            type=NodeType.EMBEDDING,
            label="Encoder Embedding",
            description=f"Token embedding, vocab={vocab_size:,}, dim={hidden_size}",
            parameters=[
                NodeParameter(name="Vocabulary Size", value=f"{vocab_size:,}", importance=4, category="Embedding"),
                NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=5, category="Embedding"),
            ],
        ))

    # Encoder
    nodes.append(ArchitectureNode(
        id="encoder",
        type=NodeType.ENCODER,
        label="Encoder",
        description=f"{enc_layers} encoder layers with self-attention",
        parameters=[
            NodeParameter(name="Layers", value=enc_layers, importance=5, category="Encoder"),
            NodeParameter(name="Heads", value=num_heads, importance=5, category="Encoder"),
            NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=5, category="Encoder"),
            NodeParameter(name="FFN Size", value=f"{ff_size:,}", importance=4, category="Encoder"),
            NodeParameter(name="Activation", value=act_fn, importance=3, category="Encoder"),
        ],
        is_collapsible=True,
        is_repeated=True,
        repeat_count=enc_layers,
    ))

    edges.append(ArchitectureEdge(id="e-in-enc", source="input", target="encoder", animated=True))

    # Decoder embedding
    nodes.append(ArchitectureNode(
        id="dec_embedding",
        type=NodeType.EMBEDDING,
        label="Decoder Embedding",
        description=f"Decoder token embedding, dim={hidden_size}",
        parameters=[
            NodeParameter(name="Vocabulary Size", value=f"{vocab_size:,}", importance=4, category="Embedding"),
            NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=5, category="Embedding"),
        ],
    ))

    # Decoder
    nodes.append(ArchitectureNode(
        id="decoder",
        type=NodeType.DECODER,
        label="Decoder",
        description=f"{dec_layers} decoder layers with self + cross attention",
        parameters=[
            NodeParameter(name="Layers", value=dec_layers, importance=5, category="Decoder"),
            NodeParameter(name="Heads", value=dec_heads, importance=5, category="Decoder"),
            NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=5, category="Decoder"),
            NodeParameter(name="FFN Size", value=f"{ff_size:,}", importance=4, category="Decoder"),
        ],
        is_collapsible=True,
        is_repeated=True,
        repeat_count=dec_layers,
    ))

    edges.append(ArchitectureEdge(id="e-dec-emb", source="dec_embedding", target="decoder", animated=True))
    edges.append(ArchitectureEdge(id="e-enc-dec", source="encoder", target="decoder", label="Cross-Attention", animated=True))

    # Output
    nodes.append(ArchitectureNode(
        id="output_head",
        type=NodeType.OUTPUT_HEAD,
        label="Output Head",
        description=f"Linear projection to vocabulary ({vocab_size:,} tokens)",
        parameters=[
            NodeParameter(name="Output Dimension", value=f"{vocab_size:,}", importance=4, category="Output"),
        ],
    ))

    edges.append(ArchitectureEdge(id="e-dec-out", source="decoder", target="output_head", animated=True))

    return nodes, edges


def _build_vision_graph(config: dict, family: ArchitectureFamily) -> tuple[list[ArchitectureNode], list[ArchitectureEdge]]:
    """Build graph for vision models (ViT, CLIP vision)."""
    nodes: list[ArchitectureNode] = []
    edges: list[ArchitectureEdge] = []

    hidden_size = config.get("hidden_size", 0)
    num_layers = config.get("num_hidden_layers", 0)
    num_heads = config.get("num_attention_heads", 0)
    intermediate_size = config.get("intermediate_size", 0)
    image_size = config.get("image_size", 224)
    patch_size = config.get("patch_size", 16)
    num_channels = config.get("num_channels", 3)
    num_patches = (image_size // patch_size) ** 2

    # Patch Embedding
    nodes.append(ArchitectureNode(
        id="patch_embedding",
        type=NodeType.PATCH_EMBEDDING,
        label="Patch Embedding",
        description=f"{image_size}×{image_size} → {num_patches} patches of {patch_size}×{patch_size}",
        parameters=[
            NodeParameter(name="Image Size", value=f"{image_size}×{image_size}", importance=4, category="Vision"),
            NodeParameter(name="Patch Size", value=f"{patch_size}×{patch_size}", importance=4, category="Vision"),
            NodeParameter(name="Num Patches", value=num_patches, importance=3, category="Vision"),
            NodeParameter(name="Channels", value=num_channels, importance=2, category="Vision"),
            NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=5, category="Vision"),
        ],
    ))

    # Transformer Stack
    nodes.append(ArchitectureNode(
        id="transformer_stack",
        type=NodeType.TRANSFORMER_STACK,
        label="Vision Transformer Stack",
        description=f"{num_layers} transformer layers",
        parameters=[
            NodeParameter(name="Layers", value=num_layers, importance=5, category="Architecture"),
            NodeParameter(name="Heads", value=num_heads, importance=5, category="Architecture"),
            NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=5, category="Architecture"),
            NodeParameter(name="FFN Size", value=f"{intermediate_size:,}", importance=4, category="Architecture"),
        ],
        is_collapsible=True,
        is_repeated=True,
        repeat_count=num_layers,
    ))

    edges.append(ArchitectureEdge(id="e-patch-stack", source="patch_embedding", target="transformer_stack", animated=True))

    # Classifier
    nodes.append(ArchitectureNode(
        id="classifier",
        type=NodeType.CLASSIFIER,
        label="Classification Head",
        description="Pooling + linear classification",
        parameters=[
            NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=4, category="Output"),
        ],
    ))

    edges.append(ArchitectureEdge(id="e-stack-cls", source="transformer_stack", target="classifier", animated=True))

    return nodes, edges


def _build_tabfm_graph(config: dict) -> tuple[list[ArchitectureNode], list[ArchitectureEdge]]:
    """Build architecture graph for Tabular Foundation Models (TabFM)."""
    nodes: list[ArchitectureNode] = []
    edges: list[ArchitectureEdge] = []

    embed_dim = config.get("embed_dim", 256)
    col_blocks = config.get("col_num_blocks", 3)
    row_blocks = config.get("row_num_blocks", 3)
    icl_blocks = config.get("icl_num_blocks", 24)
    
    col_heads = config.get("col_nhead", 4)
    row_heads = config.get("row_nhead", 8)
    icl_heads = config.get("icl_nhead", 8)
    
    max_classes = config.get("max_classes", 10)
    num_freq = config.get("num_freq", 32)
    ff_factor = config.get("ff_factor", 4)

    # 1. Feature Embedding
    nodes.append(ArchitectureNode(
        id="embedding",
        type=NodeType.EMBEDDING,
        label="Tabular Embedding",
        description=f"Embeds features to {embed_dim}-dim vectors using {num_freq} frequencies",
        parameters=[
            NodeParameter(name="Embedding Dim", value=embed_dim, importance=5, category="Embedding"),
            NodeParameter(name="Frequencies", value=num_freq, importance=3, category="Embedding"),
            NodeParameter(name="Feature Group Size", value=config.get("feature_group_size", 3), importance=2, category="Embedding"),
        ],
    ))

    # 2. Column Transformer Stack
    nodes.append(ArchitectureNode(
        id="col_transformer",
        type=NodeType.TRANSFORMER_STACK,
        label="Column Transformer",
        description=f"{col_blocks} layers of column-wise attention",
        parameters=[
            NodeParameter(name="Layers", value=col_blocks, importance=5, category="Column Attn"),
            NodeParameter(name="Heads", value=col_heads, importance=4, category="Column Attn"),
            NodeParameter(name="FFN Expansion", value=f"{ff_factor}x", importance=3, category="Column Attn"),
        ],
        is_repeated=True,
        repeat_count=col_blocks,
        children=["col_attention", "col_norm1", "col_ffn", "col_norm2"],
    ))
    edges.append(ArchitectureEdge(id="e-emb-col", source="embedding", target="col_transformer", animated=True))

    # Column stack details
    nodes.append(ArchitectureNode(
        id="col_attention",
        type=NodeType.ATTENTION,
        label="Column Self-Attention",
        description="Correlates features across columns (attributes) within a row",
        parameters=[
            NodeParameter(name="Heads", value=col_heads, importance=5, category="Attention"),
            NodeParameter(name="Head Dim", value=embed_dim // col_heads, importance=4, category="Attention"),
        ],
        parent="col_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-col-stack-attn", source="col_transformer", target="col_attention"))

    nodes.append(ArchitectureNode(
        id="col_norm1",
        type=NodeType.NORMALIZATION,
        label="LayerNorm",
        description="Post-attention Normalization",
        parent="col_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-col-attn-norm1", source="col_attention", target="col_norm1"))
    edges.append(ArchitectureEdge(id="e-col-residual-attn", source="col_transformer", target="col_norm1", label="residual", animated=True))

    nodes.append(ArchitectureNode(
        id="col_ffn",
        type=NodeType.FEED_FORWARD,
        label="FFN",
        description=f"FFN with {embed_dim * ff_factor} intermediate dimension",
        parent="col_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-col-norm1-ffn", source="col_norm1", target="col_ffn"))

    nodes.append(ArchitectureNode(
        id="col_norm2",
        type=NodeType.NORMALIZATION,
        label="LayerNorm",
        description="Post-FFN Normalization",
        parent="col_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-col-ffn-norm2", source="col_ffn", target="col_norm2"))
    edges.append(ArchitectureEdge(id="e-col-residual-ffn", source="col_norm1", target="col_norm2", label="residual", animated=True))


    # 3. Row Transformer Stack
    nodes.append(ArchitectureNode(
        id="row_transformer",
        type=NodeType.TRANSFORMER_STACK,
        label="Row Transformer",
        description=f"{row_blocks} layers of row-wise attention",
        parameters=[
            NodeParameter(name="Layers", value=row_blocks, importance=5, category="Row Attn"),
            NodeParameter(name="Heads", value=row_heads, importance=4, category="Row Attn"),
        ],
        is_repeated=True,
        repeat_count=row_blocks,
        children=["row_attention", "row_norm1", "row_ffn", "row_norm2"],
    ))
    edges.append(ArchitectureEdge(id="e-col-row", source="col_transformer", target="row_transformer", animated=True))

    # Row stack details
    nodes.append(ArchitectureNode(
        id="row_attention",
        type=NodeType.ATTENTION,
        label="Row Self-Attention",
        description="Correlates feature mappings across different table rows",
        parameters=[
            NodeParameter(name="Heads", value=row_heads, importance=5, category="Attention"),
            NodeParameter(name="Head Dim", value=embed_dim // row_heads, importance=4, category="Attention"),
        ],
        parent="row_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-row-stack-attn", source="row_transformer", target="row_attention"))

    nodes.append(ArchitectureNode(
        id="row_norm1",
        type=NodeType.NORMALIZATION,
        label="LayerNorm",
        description="Post-attention Normalization",
        parent="row_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-row-attn-norm1", source="row_attention", target="row_norm1"))
    edges.append(ArchitectureEdge(id="e-row-residual-attn", source="row_transformer", target="row_norm1", label="residual", animated=True))

    nodes.append(ArchitectureNode(
        id="row_ffn",
        type=NodeType.FEED_FORWARD,
        label="FFN",
        parent="row_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-row-norm1-ffn", source="row_norm1", target="row_ffn"))

    nodes.append(ArchitectureNode(
        id="row_norm2",
        type=NodeType.NORMALIZATION,
        label="LayerNorm",
        description="Post-FFN Normalization",
        parent="row_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-row-ffn-norm2", source="row_ffn", target="row_norm2"))
    edges.append(ArchitectureEdge(id="e-row-residual-ffn", source="row_norm1", target="row_norm2", label="residual", animated=True))


    # 4. In-Context Learning (ICL) Transformer Stack
    nodes.append(ArchitectureNode(
        id="icl_transformer",
        type=NodeType.TRANSFORMER_STACK,
        label="ICL Transformer Stack",
        description=f"{icl_blocks} layers of In-Context Learning attention",
        parameters=[
            NodeParameter(name="Layers", value=icl_blocks, importance=5, category="ICL Stack"),
            NodeParameter(name="Heads", value=icl_heads, importance=4, category="ICL Stack"),
        ],
        is_repeated=True,
        repeat_count=icl_blocks,
        children=["icl_attention", "icl_norm1", "icl_ffn", "icl_norm2"],
    ))
    edges.append(ArchitectureEdge(id="e-row-icl", source="row_transformer", target="icl_transformer", animated=True))

    # ICL stack details
    nodes.append(ArchitectureNode(
        id="icl_attention",
        type=NodeType.ATTENTION,
        label="ICL Self-Attention",
        parameters=[
            NodeParameter(name="Heads", value=icl_heads, importance=5, category="Attention"),
            NodeParameter(name="Head Dim", value=embed_dim // icl_heads, importance=4, category="Attention"),
        ],
        parent="icl_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-icl-stack-attn", source="icl_transformer", target="icl_attention"))

    nodes.append(ArchitectureNode(
        id="icl_norm1",
        type=NodeType.NORMALIZATION,
        label="LayerNorm",
        description="Post-attention Normalization",
        parent="icl_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-icl-attn-norm1", source="icl_attention", target="icl_norm1"))
    edges.append(ArchitectureEdge(id="e-icl-residual-attn", source="icl_transformer", target="icl_norm1", label="residual", animated=True))

    nodes.append(ArchitectureNode(
        id="icl_ffn",
        type=NodeType.FEED_FORWARD,
        label="FFN",
        parent="icl_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-icl-norm1-ffn", source="icl_norm1", target="icl_ffn"))

    nodes.append(ArchitectureNode(
        id="icl_norm2",
        type=NodeType.NORMALIZATION,
        label="LayerNorm",
        description="Post-FFN Normalization",
        parent="icl_transformer",
    ))
    edges.append(ArchitectureEdge(id="e-icl-ffn-norm2", source="icl_ffn", target="icl_norm2"))
    edges.append(ArchitectureEdge(id="e-icl-residual-ffn", source="icl_norm1", target="icl_norm2", label="residual", animated=True))


    # 5. Classifier Output Head
    nodes.append(ArchitectureNode(
        id="classifier",
        type=NodeType.CLASSIFIER,
        label="Classifier Head",
        description=f"Linear mapping to classification targets (max {max_classes} classes)",
        parameters=[
            NodeParameter(name="Classes", value=max_classes, importance=4, category="Output"),
            NodeParameter(name="Is Classifier", value=config.get("is_classifier", True), importance=3, category="Output"),
        ],
    ))
    edges.append(ArchitectureEdge(id="e-icl-cls", source="icl_transformer", target="classifier", animated=True))

    return nodes, edges


def _build_generic_graph(config: dict) -> tuple[list[ArchitectureNode], list[ArchitectureEdge]]:
    """Fallback: build a simple graph showing key components."""
    nodes: list[ArchitectureNode] = []
    edges: list[ArchitectureEdge] = []

    hidden_size = _get_normalized_field(config, "hidden_size", "d_model", "n_embd", default=0)
    num_layers = _get_normalized_field(config, "num_hidden_layers", "n_layer", "num_layers", default=0)
    vocab_size = config.get("vocab_size", 0)

    nodes.append(ArchitectureNode(
        id="input",
        type=NodeType.EMBEDDING,
        label="Input",
        description=f"Input embedding, dim={hidden_size}",
        parameters=[
            NodeParameter(name="Hidden Size", value=f"{hidden_size:,}", importance=5, category="Input"),
            NodeParameter(name="Vocab Size", value=f"{vocab_size:,}", importance=4, category="Input"),
        ],
    ))

    if num_layers > 0:
        nodes.append(ArchitectureNode(
            id="transformer_stack",
            type=NodeType.TRANSFORMER_STACK,
            label="Transformer Stack",
            description=f"{num_layers} layers",
            parameters=[
                NodeParameter(name="Layers", value=num_layers, importance=5, category="Architecture"),
            ],
            is_collapsible=True,
            is_repeated=True,
            repeat_count=num_layers,
        ))
        edges.append(ArchitectureEdge(id="e-in-stack", source="input", target="transformer_stack", animated=True))

        nodes.append(ArchitectureNode(
            id="output",
            type=NodeType.OUTPUT_HEAD,
            label="Output",
            description="Output projection",
        ))
        edges.append(ArchitectureEdge(id="e-stack-out", source="transformer_stack", target="output", animated=True))
    else:
        nodes.append(ArchitectureNode(
            id="output",
            type=NodeType.OUTPUT_HEAD,
            label="Output",
            description="Model output",
        ))
        edges.append(ArchitectureEdge(id="e-in-out", source="input", target="output", animated=True))

    return nodes, edges


# ---------------------------------------------------------
# Main parser class
# ---------------------------------------------------------

class ArchitectureParser:
    """Parses HuggingFace config.json into architecture graphs."""

    def parse_architecture(self, config: dict) -> ArchitectureGraph:
        """Parse config into a full architecture graph."""
        family = detect_family(config)
        arch_type = detect_architecture_type(family)
        features = detect_features(config)

        logger.info(f"Parsing architecture: family={family.value}, type={arch_type.value}")

        # Build graph based on architecture type
        if family == ArchitectureFamily.TABFM:
            nodes, edges = _build_tabfm_graph(config)
        elif arch_type == ArchitectureType.DECODER_ONLY:
            nodes, edges = _build_decoder_only_graph(config, family)
        elif arch_type == ArchitectureType.ENCODER_ONLY:
            nodes, edges = _build_encoder_only_graph(config, family)
        elif arch_type == ArchitectureType.ENCODER_DECODER:
            nodes, edges = _build_encoder_decoder_graph(config, family)
        elif arch_type == ArchitectureType.VISION:
            nodes, edges = _build_vision_graph(config, family)
        else:
            nodes, edges = _build_generic_graph(config)

        # Estimate total parameters
        total_params = self._estimate_parameters(config)

        # Build summary
        model_type = config.get("model_type", "unknown")
        hidden_size = _get_normalized_field(config, "hidden_size", "d_model", "n_embd", default=0)
        num_layers = _get_normalized_field(config, "num_hidden_layers", "n_layer", "num_layers", default=0)
        summary = f"{model_type.upper()} — {arch_type.value.replace('_', ' ').title()} with {num_layers} layers, {hidden_size}-dim hidden"

        return ArchitectureGraph(
            nodes=nodes,
            edges=edges,
            architecture_family=family,
            architecture_type=arch_type,
            total_parameters=total_params,
            summary=summary,
            features=features,
        )

    def annotate_config(self, config: dict) -> AnnotatedConfig:
        """Create annotated config with descriptions for each field."""
        parameters: list[ConfigParameter] = []
        model_type = config.get("model_type", "")
        arch_class = ""
        if config.get("architectures"):
            arch_class = config["architectures"][0]

        for key, value in config.items():
            annotation = CONFIG_ANNOTATIONS.get(key, {})
            parameters.append(ConfigParameter(
                name=key,
                value=value,
                description=annotation.get("description", ""),
                importance=annotation.get("importance", 2),
                impact=annotation.get("impact", ""),
                category=annotation.get("category", "General"),
            ))

        # Sort by importance descending
        parameters.sort(key=lambda p: p.importance, reverse=True)

        return AnnotatedConfig(
            raw_config=config,
            parameters=parameters,
            model_type=model_type,
            architecture_class=arch_class,
        )

    def _estimate_parameters(self, config: dict) -> Optional[int]:
        """Estimate total parameter count from config dimensions."""
        hidden = _get_normalized_field(config, "hidden_size", "d_model", "n_embd", default=0)
        layers = _get_normalized_field(config, "num_hidden_layers", "n_layer", "num_layers", default=0)
        vocab = config.get("vocab_size", 0)
        intermediate = _get_normalized_field(config, "intermediate_size", "d_ff", "n_inner", default=0)

        if not hidden or not layers or not vocab:
            return None

        if not intermediate:
            intermediate = hidden * 4

        # Rough estimation: embedding + layers * (attn + ffn) + output
        embedding_params = vocab * hidden
        attn_params_per_layer = 4 * hidden * hidden  # Q, K, V, O projections
        ffn_params_per_layer = 2 * hidden * intermediate  # Up + Down (simplified for gated: 3x)

        # Check for gated MLP
        act_fn = _get_normalized_field(config, "hidden_act", "activation_function", default="")
        if str(act_fn).lower() in ("silu", "swiglu"):
            ffn_params_per_layer = 3 * hidden * intermediate  # Gate + Up + Down

        layer_params = (attn_params_per_layer + ffn_params_per_layer) * layers
        output_params = vocab * hidden if not config.get("tie_word_embeddings", False) else 0

        return embedding_params + layer_params + output_params


# Global parser instance
parser = ArchitectureParser()
