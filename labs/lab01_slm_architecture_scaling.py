#!/usr/bin/env python3
"""Lab 01: SLM Architecture & KV-Cache Scaling (Pure-Stdlib Zero-GPU Lab).

Compares KV-cache memory growth at 128K context across uniform dense attention,
local+global interleaved attention (Gemma 4 E4B style), and Mamba-2 + attention
hybrids (Nemotron Nano 9B v2 style), grounded in Table 2 of slm-survey-2501-05465.txt.
"""
from __future__ import annotations

import json


def kv_cache_bytes_fp16(
    context_len: int,
    global_layers: int,
    local_layers: int,
    window: int,
    kv_heads: int,
    head_dim: int,
    ssm_layers: int = 0,
    ssm_state_bytes_per_layer: int = 262_144,
) -> int:
    """Compute FP16 KV-cache + constant SSM state footprint in bytes for batch=1."""
    bytes_per_token_per_layer = 2 * kv_heads * head_dim * 2  # K and V in FP16 (2 bytes)
    global_bytes = global_layers * context_len * bytes_per_token_per_layer
    local_bytes = local_layers * min(context_len, window) * bytes_per_token_per_layer
    ssm_bytes = ssm_layers * ssm_state_bytes_per_layer
    return global_bytes + local_bytes + ssm_bytes


def simulate() -> dict:
    ctx = 131_072  # 128K tokens (Table 2 standard)

    # Configurations directly from slm-survey-2501-05465.txt Table 1 & Table 2
    # 1. Uniform dense MHA baseline (Llama2-7B style: 32 layers, 32 kv_heads, head_dim=128)
    uniform_mha_gb = kv_cache_bytes_fp16(
        context_len=ctx, global_layers=32, local_layers=0, window=0, kv_heads=32, head_dim=128
    ) / (1024 ** 3)

    # 2. Uniform GQA (Ministral 3 8B style: 34 layers, 8 kv_heads, head_dim=128)
    uniform_gqa_gb = kv_cache_bytes_fp16(
        context_len=ctx, global_layers=34, local_layers=0, window=0, kv_heads=8, head_dim=128
    ) / (1024 ** 3)

    # 3. Interleaved Local + Global (Gemma 4 E4B style: 35 local w=512 + 7 global, 2 kv_heads, head_dim=256/512 approx)
    # Using head_dim=256 for local and 512 for global per Table 2 note
    gemma4_local = kv_cache_bytes_fp16(
        context_len=ctx, global_layers=0, local_layers=35, window=512, kv_heads=2, head_dim=256
    )
    gemma4_global = kv_cache_bytes_fp16(
        context_len=ctx, global_layers=7, local_layers=0, window=0, kv_heads=2, head_dim=512
    )
    gemma4_hybrid_gb = (gemma4_local + gemma4_global) / (1024 ** 3)

    # 4. Hybrid Mamba-2 + Attention (Nemotron Nano 9B v2: 4 attention + 27 Mamba-2, 8 kv_heads, head_dim=128)
    nemotron_hybrid_gb = kv_cache_bytes_fp16(
        context_len=ctx,
        global_layers=4,
        local_layers=0,
        window=0,
        kv_heads=8,
        head_dim=128,
        ssm_layers=27,
    ) / (1024 ** 3)

    return {
        "lab_id": "lab01_slm_architecture_scaling",
        "topic": "SLM Architecture & Data Efficiency",
        "fundamental_limit": "sample_support",
        "metrics": {
            "context_tokens": ctx,
            "uniform_mha_kv_gb": round(uniform_mha_gb, 3),
            "uniform_gqa_kv_gb": round(uniform_gqa_gb, 3),
            "gemma4_e4b_hybrid_kv_gb": round(gemma4_hybrid_gb, 3),
            "nemotron_nano_9b_v2_hybrid_kv_gb": round(nemotron_hybrid_gb, 3),
            "gemma4_vs_uniform_gqa_reduction_x": round(uniform_gqa_gb / gemma4_hybrid_gb, 2),
            "nemotron_vs_uniform_gqa_reduction_x": round(uniform_gqa_gb / nemotron_hybrid_gb, 2),
        },
        "takeaway": (
            f"At 128K context, interleaving local/global attention (Gemma 4 E4B: {gemma4_hybrid_gb:.2f} GB) "
            f"or Mamba-2 + sparse attention (Nemotron Nano 9B v2: {nemotron_hybrid_gb:.2f} GB) cuts KV-cache "
            f"memory by {uniform_gqa_gb / gemma4_hybrid_gb:.1f}x–{uniform_gqa_gb / nemotron_hybrid_gb:.1f}x "
            f"versus uniform GQA ({uniform_gqa_gb:.2f} GB), keeping 128K serving inside a single 16–24 GB GPU."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
