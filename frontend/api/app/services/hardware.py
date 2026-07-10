"""Hardware estimation service."""

from __future__ import annotations

from typing import Any

from ..models.schemas import HardwareEstimate
from ..utils import get_logger

logger = get_logger("services.hardware")


# GPU specifications database
GPU_SPECS = [
    {"name": "NVIDIA RTX 3060", "vram_gb": 12, "tflops_fp16": 12.7, "price_tier": "budget"},
    {"name": "NVIDIA RTX 3090", "vram_gb": 24, "tflops_fp16": 35.6, "price_tier": "prosumer"},
    {"name": "NVIDIA RTX 4060 Ti", "vram_gb": 16, "tflops_fp16": 22.1, "price_tier": "budget"},
    {"name": "NVIDIA RTX 4070 Ti", "vram_gb": 12, "tflops_fp16": 40.1, "price_tier": "mid"},
    {"name": "NVIDIA RTX 4080", "vram_gb": 16, "tflops_fp16": 48.7, "price_tier": "prosumer"},
    {"name": "NVIDIA RTX 4090", "vram_gb": 24, "tflops_fp16": 82.6, "price_tier": "prosumer"},
    {"name": "NVIDIA A100 40GB", "vram_gb": 40, "tflops_fp16": 77.97, "price_tier": "datacenter"},
    {"name": "NVIDIA A100 80GB", "vram_gb": 80, "tflops_fp16": 77.97, "price_tier": "datacenter"},
    {"name": "NVIDIA H100 80GB", "vram_gb": 80, "tflops_fp16": 267.6, "price_tier": "datacenter"},
    {"name": "NVIDIA L4", "vram_gb": 24, "tflops_fp16": 30.3, "price_tier": "cloud"},
    {"name": "NVIDIA L40", "vram_gb": 48, "tflops_fp16": 90.5, "price_tier": "datacenter"},
    {"name": "NVIDIA L40S", "vram_gb": 48, "tflops_fp16": 91.6, "price_tier": "datacenter"},
    {"name": "Apple M1 Pro", "vram_gb": 16, "tflops_fp16": 5.2, "price_tier": "consumer"},
    {"name": "Apple M2 Max", "vram_gb": 32, "tflops_fp16": 13.5, "price_tier": "prosumer"},
    {"name": "Apple M3 Max", "vram_gb": 48, "tflops_fp16": 14.2, "price_tier": "prosumer"},
    {"name": "Apple M4 Max", "vram_gb": 64, "tflops_fp16": 17.4, "price_tier": "prosumer"},
]


def estimate_hardware(config: dict[str, Any], total_params: int | None = None) -> HardwareEstimate:
    """Estimate hardware requirements from model config."""

    # Calculate total params if not provided
    if total_params is None:
        total_params = _estimate_params_from_config(config)

    if total_params == 0:
        return HardwareEstimate()

    # Memory estimates (bytes per parameter)
    fp32_bytes = total_params * 4
    fp16_bytes = total_params * 2
    int8_bytes = total_params * 1
    int4_bytes = total_params * 0.5

    # Convert to GB (with ~20% overhead for KV cache, activations)
    overhead = 1.2
    fp32_gb = round(fp32_bytes / 1e9 * overhead, 2)
    fp16_gb = round(fp16_bytes / 1e9 * overhead, 2)
    int8_gb = round(int8_bytes / 1e9 * overhead, 2)
    int4_gb = round(int4_bytes / 1e9 * overhead, 2)

    # CPU RAM estimate (need to load model + overhead)
    cpu_ram_gb = round(fp16_gb * 2.5, 2)

    # Disk estimate
    disk_gb = round(fp16_bytes / 1e9 * 1.1, 2)

    # GPU recommendations
    recommended_gpus = []
    for gpu in GPU_SPECS:
        fits_fp16 = gpu["vram_gb"] >= fp16_gb
        fits_int8 = gpu["vram_gb"] >= int8_gb
        fits_int4 = gpu["vram_gb"] >= int4_gb

        if fits_int4:
            recommended_gpus.append({
                "name": gpu["name"],
                "vram_gb": gpu["vram_gb"],
                "price_tier": gpu["price_tier"],
                "fits_fp16": fits_fp16,
                "fits_int8": fits_int8,
                "fits_int4": fits_int4,
                "recommended_precision": "FP16" if fits_fp16 else ("INT8" if fits_int8 else "INT4"),
            })

    # Rough tokens/sec estimation (very approximate)
    tokens_per_sec = {}
    for gpu in recommended_gpus[:6]:
        gpu_spec = next((g for g in GPU_SPECS if g["name"] == gpu["name"]), None)
        if gpu_spec:
            # Very rough: tflops correlates loosely with tokens/sec
            base_tps = gpu_spec["tflops_fp16"] * 0.8
            # Adjust for model size (larger models = fewer tokens/sec)
            size_factor = max(0.1, 1.0 - (total_params / 1e10) * 0.3)
            precision_factor = 1.0 if gpu["fits_fp16"] else (1.3 if gpu["fits_int8"] else 1.5)
            tps = round(base_tps * size_factor * precision_factor, 1)
            tokens_per_sec[gpu["name"]] = tps

    return HardwareEstimate(
        total_parameters=total_params,
        fp32_memory_gb=fp32_gb,
        fp16_memory_gb=fp16_gb,
        int8_memory_gb=int8_gb,
        int4_memory_gb=int4_gb,
        estimated_cpu_ram_gb=cpu_ram_gb,
        estimated_disk_gb=disk_gb,
        recommended_gpus=recommended_gpus,
        estimated_tokens_per_sec=tokens_per_sec,
    )


def _estimate_params_from_config(config: dict[str, Any]) -> int:
    """Estimate parameters from config fields."""
    hidden = config.get("hidden_size") or config.get("d_model") or config.get("n_embd") or 0
    layers = config.get("num_hidden_layers") or config.get("n_layer") or config.get("num_layers") or 0
    vocab = config.get("vocab_size", 0)
    intermediate = config.get("intermediate_size") or config.get("d_ff") or config.get("n_inner") or (hidden * 4)

    if not hidden or not layers or not vocab:
        return 0

    emb = vocab * hidden
    attn = 4 * hidden * hidden * layers
    ffn = 2 * hidden * intermediate * layers

    act = (config.get("hidden_act") or config.get("activation_function") or "")
    if "silu" in str(act).lower():
        ffn = 3 * hidden * intermediate * layers

    output = vocab * hidden if not config.get("tie_word_embeddings") else 0

    return emb + attn + ffn + output
