#!/usr/bin/env python3
"""Lab 07: On-Device & Edge SLM Serving — RAM/VRAM Ceiling, KV-Cache, Bandwidth & Thermal Throttling."""
from __future__ import annotations

import json
from typing import Any


def simulate() -> dict[str, Any]:
    """Evaluate consumer edge devices against FP16/INT4 footprints, KV ceilings, and memory-bandwidth tok/s."""
    devices = [
        {
            "device": "smartphone_8gb",
            "total_ram_gb": 8.0,
            "usable_ram_gb": 4.8,  # OS + foreground app headroom
            "bandwidth_gb_s": 68.0,
            "thermal_sustained_factor": 0.52,  # ~50% drop within 2 iterations (SLM Survey Sec 4.5)
        },
        {
            "device": "jetson_orin_nano_8gb_15w",
            "total_ram_gb": 8.0,
            "usable_ram_gb": 6.2,
            "bandwidth_gb_s": 68.0,
            "thermal_sustained_factor": 0.90,
        },
        {
            "device": "laptop_16gb_unified",
            "total_ram_gb": 16.0,
            "usable_ram_gb": 12.0,
            "bandwidth_gb_s": 150.0,
            "thermal_sustained_factor": 0.85,
        },
        {
            "device": "consumer_gpu_24gb",
            "total_ram_gb": 24.0,
            "usable_ram_gb": 22.0,
            "bandwidth_gb_s": 1008.0,
            "thermal_sustained_factor": 0.98,
        },
    ]

    # Models: total params, active params, KV bytes per token (FP16 KV, accounting for GQA/hybrid ratio)
    models = [
        {
            "model": "slm_1.5b_dense",
            "total_params_b": 1.5,
            "active_params_b": 1.5,
            "kv_kb_per_token": 28.0,
        },
        {
            "model": "slm_3b_hybrid_20pct_attn",
            "total_params_b": 3.0,
            "active_params_b": 3.0,
            "kv_kb_per_token": 12.0,  # 80% SSM/DeltaNet + 20% attn shrinks KV cache ~5x
        },
        {
            "model": "slm_7b_dense_gqa",
            "total_params_b": 7.0,
            "active_params_b": 7.0,
            "kv_kb_per_token": 128.0,
        },
        {
            "model": "moe_20b_a3b_sparse",
            "total_params_b": 20.0,
            "active_params_b": 3.2,
            "kv_kb_per_token": 96.0,
        },
    ]

    precisions = [
        {"precision": "FP16", "bytes_per_param": 2.0},
        {"precision": "INT4", "bytes_per_param": 0.55},  # 0.5B weights + group scales/zeros overhead
    ]

    runtime_overhead_gb = 0.45
    bw_efficiency = 0.72  # Practical achievable memory bandwidth utilization
    eval_context_tokens = 4096

    evaluations = []
    for d in devices:
        for m in models:
            for p in precisions:
                weight_gb = m["total_params_b"] * p["bytes_per_param"]
                active_read_gb = m["active_params_b"] * p["bytes_per_param"]
                kv_at_4k_gb = (m["kv_kb_per_token"] * eval_context_tokens) / (1024.0 * 1024.0)
                total_needed_gb = weight_gb + kv_at_4k_gb + runtime_overhead_gb
                fits_4k = total_needed_gb <= d["usable_ram_gb"]

                if weight_gb + runtime_overhead_gb >= d["usable_ram_gb"]:
                    max_context_tokens = 0
                else:
                    kv_budget_kb = (d["usable_ram_gb"] - weight_gb - runtime_overhead_gb) * 1024.0 * 1024.0
                    max_context_tokens = int(kv_budget_kb // m["kv_kb_per_token"])

                if fits_4k:
                    bytes_per_token_gb = active_read_gb + kv_at_4k_gb
                    peak_tok_s = (d["bandwidth_gb_s"] * bw_efficiency) / bytes_per_token_gb
                    sustained_tok_s = peak_tok_s * d["thermal_sustained_factor"]
                else:
                    peak_tok_s = 0.0
                    sustained_tok_s = 0.0

                evaluations.append(
                    {
                        "device": d["device"],
                        "model": m["model"],
                        "precision": p["precision"],
                        "weight_gb": round(weight_gb, 2),
                        "fits_at_4k_ctx": fits_4k,
                        "max_context_tokens": min(max_context_tokens, 262144),
                        "peak_tok_s": round(peak_tok_s, 1),
                        "sustained_tok_s": round(sustained_tok_s, 1),
                    }
                )

    phone_3b_int4 = next(
        e for e in evaluations if e["device"] == "smartphone_8gb" and e["model"] == "slm_3b_hybrid_20pct_attn" and e["precision"] == "INT4"
    )
    phone_7b_int4 = next(
        e for e in evaluations if e["device"] == "smartphone_8gb" and e["model"] == "slm_7b_dense_gqa" and e["precision"] == "INT4"
    )
    laptop_moe_int4 = next(
        e for e in evaluations if e["device"] == "laptop_16gb_unified" and e["model"] == "moe_20b_a3b_sparse" and e["precision"] == "INT4"
    )
    gpu_7b_int4 = next(
        e for e in evaluations if e["device"] == "consumer_gpu_24gb" and e["model"] == "slm_7b_dense_gqa" and e["precision"] == "INT4"
    )

    return {
        "lab_id": "lab07_edge_on_device_slm_serving",
        "slug": "07-on-device-and-edge-slm-serving",
        "title": "On-Device & Edge SLM Serving: RAM Ceiling, KV-Cache & Thermal Throttling",
        "verified": True,
        "evaluations": evaluations,
        "metrics": {
            "phone_3b_hybrid_int4_peak_tok_s": phone_3b_int4["peak_tok_s"],
            "phone_3b_hybrid_int4_sustained_tok_s": phone_3b_int4["sustained_tok_s"],
            "phone_7b_int4_fits_4k": phone_7b_int4["fits_at_4k_ctx"],
            "laptop_16gb_moe20b_int4_fits_4k": laptop_moe_int4["fits_at_4k_ctx"],
            "consumer_24gb_7b_int4_sustained_tok_s": gpu_7b_int4["sustained_tok_s"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
