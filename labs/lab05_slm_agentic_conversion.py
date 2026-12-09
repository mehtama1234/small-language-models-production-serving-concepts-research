#!/usr/bin/env python3
"""Lab 05: Heterogeneous Agentic Trace Conversion (SLM Specialist vs Frontier LLM)."""
from __future__ import annotations

import json
from typing import Any


def simulate() -> dict[str, Any]:
    """Simulate LLM-to-SLM agent conversion across audited open-source agent profiles."""
    # Pinned pricing anchor from routellm-cascade-routing-2406-18665.txt Appendix D
    llm_cost_per_m_tokens = 24.70
    # 10-30x cheaper serving anchor from nvidia-slm-agentic-ai-2506-02153.txt Sec 3.2 (using 20x midpoint)
    slm_cost_ratio = 20.0
    slm_cost_per_m_tokens = llm_cost_per_m_tokens / slm_cost_ratio

    tokens_per_call = 500
    calls_per_episode = 12
    llm_latency_ms = 1100.0
    slm_latency_ms = 110.0  # 10x lower single-GPU latency
    slm_fallback_rate = 0.05  # 5% of routine calls fail confidence gate and escalate
    lora_finetune_cost_usd = 24.0  # ~6 GPU-hours on a $4/hr GPU (Sec 3.2: "a few GPU-hours")

    # Replaceable shares from nvidia-slm-agentic-ai-2506-02153.txt Appendix B + high-routine ceiling
    workloads = [
        {"name": "open_operator", "routine_share": 0.40},
        {"name": "metagpt", "routine_share": 0.60},
        {"name": "cradle", "routine_share": 0.70},
        {"name": "high_routine_80pct", "routine_share": 0.80},
    ]

    llm_episode_cost = (calls_per_episode * tokens_per_call / 1_000_000.0) * llm_cost_per_m_tokens
    llm_episode_latency_ms = calls_per_episode * llm_latency_ms

    scenarios = []
    for w in workloads:
        r = w["routine_share"]
        # Effective shares: routine calls run SLM; 5% of routine calls also escalate to LLM
        slm_calls = calls_per_episode * r
        llm_calls = calls_per_episode * ((1.0 - r) + r * slm_fallback_rate)

        het_cost = (
            (slm_calls * tokens_per_call / 1_000_000.0) * slm_cost_per_m_tokens
            + (llm_calls * tokens_per_call / 1_000_000.0) * llm_cost_per_m_tokens
        )
        het_latency_ms = slm_calls * slm_latency_ms + llm_calls * llm_latency_ms

        cost_reduction_pct = (1.0 - het_cost / llm_episode_cost) * 100.0
        latency_speedup_x = llm_episode_latency_ms / het_latency_ms
        savings_per_episode = llm_episode_cost - het_cost
        breakeven_episodes = int(round(lora_finetune_cost_usd / savings_per_episode))

        scenarios.append(
            {
                "workload": w["name"],
                "routine_share": r,
                "llm_only_episode_cost_usd": round(llm_episode_cost, 6),
                "heterogeneous_episode_cost_usd": round(het_cost, 6),
                "cost_reduction_pct": round(cost_reduction_pct, 2),
                "llm_only_latency_ms": round(llm_episode_latency_ms, 1),
                "heterogeneous_latency_ms": round(het_latency_ms, 1),
                "latency_speedup_x": round(latency_speedup_x, 2),
                "breakeven_episodes_for_lora": breakeven_episodes,
            }
        )

    metagpt = next(s for s in scenarios if s["workload"] == "metagpt")
    cradle = next(s for s in scenarios if s["workload"] == "cradle")

    return {
        "lab_id": "lab05_slm_agentic_conversion",
        "slug": "05-slms-for-agentic-ai-and-tool-use",
        "title": "Heterogeneous Agentic Trace Conversion (SLM vs Frontier LLM)",
        "verified": True,
        "assumptions": {
            "llm_cost_per_m_tokens_usd": llm_cost_per_m_tokens,
            "slm_cost_per_m_tokens_usd": round(slm_cost_per_m_tokens, 4),
            "slm_fallback_escalation_rate": slm_fallback_rate,
            "calls_per_episode": calls_per_episode,
            "tokens_per_call": tokens_per_call,
            "lora_finetune_cost_usd": lora_finetune_cost_usd,
        },
        "scenarios": scenarios,
        "metrics": {
            "metagpt_cost_reduction_pct": metagpt["cost_reduction_pct"],
            "metagpt_latency_speedup_x": metagpt["latency_speedup_x"],
            "cradle_cost_reduction_pct": cradle["cost_reduction_pct"],
            "cradle_breakeven_episodes": cradle["breakeven_episodes_for_lora"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
