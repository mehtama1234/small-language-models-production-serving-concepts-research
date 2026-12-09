#!/usr/bin/env python3
"""Lab 08: Production SLM Unit Economics & P99 TTFT/TPOT SLO Compliance."""
from __future__ import annotations

import json
from typing import Any


def _evaluate_deployment(
    name: str,
    gpus: int,
    gpu_hourly_usd: float,
    weight_gb: float,
    hbm_bw_gb_s_per_gpu: float,
    prefill_tok_s_total: float,
    tp_allreduce_ms_per_tok: float,
    max_kv_batch: int,
    compute_knee_batch: int,
    qps_grid: list[float],
    prompt_tokens: int,
    output_tokens: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
) -> dict[str, Any]:
    """Sweep QPS and compute batch saturation, P99 TTFT/TPOT, SLO pass, and $/1M tokens."""
    hourly_cost = gpus * gpu_hourly_usd
    bw_eff = 0.72
    total_bw_gb_s = gpus * hbm_bw_gb_s_per_gpu * bw_eff
    base_weight_tpot_ms = (weight_gb / total_bw_gb_s) * 1000.0 + tp_allreduce_ms_per_tok
    base_prefill_ms = (prompt_tokens / prefill_tok_s_total) * 1000.0

    # Max steady-state throughput at SLO-safe batch ceiling
    rows = []
    best_slo_cost = None
    max_slo_qps = 0.0

    for qps in qps_grid:
        # Iterative fixed-point for active batch size B = qps * mean_decode_duration
        tpot_ms = base_weight_tpot_ms
        for _ in range(8):
            decode_sec = (output_tokens * tpot_ms) / 1000.0
            active_batch = qps * decode_sec
            # Compute pressure kicks in above compute_knee_batch
            compute_mult = 1.0 + max(0.0, (active_batch - compute_knee_batch) / compute_knee_batch) * 0.85
            tpot_ms = base_weight_tpot_ms * compute_mult

        # Utilization rho relative to KV batch ceiling
        rho = active_batch / max_kv_batch
        if rho >= 0.96:
            p99_ttft_ms = 9999.0
            p99_tpot_ms = round(tpot_ms * 1.4, 2)
            slo_pass = False
        else:
            # M/G/1-style P99 queuing delay spike near saturation
            queue_ms = base_prefill_ms * (rho / max(0.04, 1.0 - rho)) * 2.3
            p99_ttft_ms = round(base_prefill_ms + queue_ms, 1)
            p99_tpot_ms = round(tpot_ms * (1.0 + 0.25 * rho), 2)
            slo_pass = (p99_ttft_ms <= slo_ttft_ms) and (p99_tpot_ms <= slo_tpot_ms)

        tokens_per_hour = qps * (prompt_tokens + output_tokens) * 3600.0
        usd_per_m_tokens = hourly_cost / (tokens_per_hour / 1_000_000.0)

        if slo_pass:
            max_slo_qps = qps
            best_slo_cost = usd_per_m_tokens

        rows.append(
            {
                "qps": qps,
                "active_batch": round(active_batch, 1),
                "utilization_pct": round(min(100.0, rho * 100.0), 1),
                "p99_ttft_ms": p99_ttft_ms,
                "p99_tpot_ms": p99_tpot_ms,
                "slo_compliant": slo_pass,
                "usd_per_m_tokens": round(usd_per_m_tokens, 4),
            }
        )

    return {
        "deployment": name,
        "gpus": gpus,
        "hourly_cost_usd": hourly_cost,
        "max_slo_qps": max_slo_qps,
        "best_slo_usd_per_m_tokens": round(best_slo_cost, 4) if best_slo_cost is not None else None,
        "sweep": rows,
    }


def simulate() -> dict[str, Any]:
    """Compare single-GPU 8B SLM vs 4-GPU 70B LLM unit economics under P99 SLOs."""
    prompt_tokens = 512
    output_tokens = 256
    slo_ttft_ms = 500.0
    slo_tpot_ms = 40.0
    serverless_api_usd_per_m = 1.00  # Reference shared API price for idle-GPU inversion check

    qps_grid = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0]

    # Single-GPU 8B SLM (1x 80GB GPU, FP8 weights ~8.5GB, zero TP all-reduce)
    slm = _evaluate_deployment(
        name="slm_8b_1x_gpu_fp8",
        gpus=1,
        gpu_hourly_usd=2.00,
        weight_gb=8.5,
        hbm_bw_gb_s_per_gpu=2000.0,
        prefill_tok_s_total=18000.0,
        tp_allreduce_ms_per_tok=0.0,
        max_kv_batch=160,
        compute_knee_batch=64,
        qps_grid=qps_grid,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
    )

    # 4-GPU Tensor-Parallel 70B LLM (4x 80GB GPUs, FP8 weights ~74GB, TP all-reduce overhead)
    llm = _evaluate_deployment(
        name="llm_70b_4x_gpu_tp4_fp8",
        gpus=4,
        gpu_hourly_usd=2.00,
        weight_gb=74.0,
        hbm_bw_gb_s_per_gpu=2000.0,
        prefill_tok_s_total=7500.0,
        tp_allreduce_ms_per_tok=4.5,
        max_kv_batch=64,
        compute_knee_batch=24,
        qps_grid=qps_grid,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        slo_ttft_ms=slo_ttft_ms,
        slo_tpot_ms=slo_tpot_ms,
    )

    slm_low_qps = next(r for r in slm["sweep"] if r["qps"] == 0.2)
    breakeven_qps_vs_api = slm["hourly_cost_usd"] / (
        (prompt_tokens + output_tokens) * 3600.0 / 1_000_000.0 * serverless_api_usd_per_m
    )
    unit_cost_advantage_x = round(
        llm["best_slo_usd_per_m_tokens"] / slm["best_slo_usd_per_m_tokens"], 2
    )

    return {
        "lab_id": "lab08_production_slm_unit_economics",
        "slug": "08-production-slm-unit-economics-and-slos",
        "title": "Production SLM vs Multi-GPU LLM Unit Economics & P99 SLOs",
        "verified": True,
        "slo_targets": {
            "p99_ttft_ms": slo_ttft_ms,
            "p99_tpot_ms": slo_tpot_ms,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
        },
        "deployments": {
            "slm_8b_1x_gpu": slm,
            "llm_70b_4x_gpu": llm,
        },
        "metrics": {
            "slm_max_slo_qps": slm["max_slo_qps"],
            "llm_max_slo_qps": llm["max_slo_qps"],
            "slm_best_slo_usd_per_m": slm["best_slo_usd_per_m_tokens"],
            "llm_best_slo_usd_per_m": llm["best_slo_usd_per_m_tokens"],
            "saturated_unit_cost_advantage_x": unit_cost_advantage_x,
            "slm_low_qps_0_2_usd_per_m": slm_low_qps["usd_per_m_tokens"],
            "slm_breakeven_qps_vs_1usd_api": round(breakeven_qps_vs_api, 3),
        },
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
