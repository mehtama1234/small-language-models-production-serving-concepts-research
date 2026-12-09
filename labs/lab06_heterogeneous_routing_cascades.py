#!/usr/bin/env python3
"""Lab 06: RouteLLM Threshold Sweep, APGR, CPT, and Distribution-Shift Penalty."""
from __future__ import annotations

import json
import math
import random
from typing import Any


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _evaluate_router(
    queries: list[dict[str, float]],
    score_key: str,
    strong_cost_per_m: float,
    weak_cost_per_m: float,
) -> dict[str, Any]:
    """Compute PGR curve, APGR, CPT(50%), CPT(80%), and cost-saving ratios."""
    n = len(queries)
    r_strong = sum(q["q_strong"] for q in queries) / n
    r_weak = sum(q["q_weak"] for q in queries) / n
    gap = r_strong - r_weak

    # Sort descending by predicted strong-win probability so top k go to strong model
    ranked = sorted(queries, key=lambda q: q[score_key], reverse=True)

    # Discretize strong-call budget c_i in {10%, 20%, ..., 100%} per RouteLLM Eq. 8
    pgr_points = []
    sweep = []
    for pct in range(0, 105, 10):
        k = int(round(n * pct / 100.0))
        routed_quality = (
            sum(q["q_strong"] for q in ranked[:k]) + sum(q["q_weak"] for q in ranked[k:])
        ) / n
        pgr = (routed_quality - r_weak) / gap if gap > 0 else 0.0
        strong_frac = k / n
        avg_cost = strong_frac * strong_cost_per_m + (1.0 - strong_frac) * weak_cost_per_m
        saving_vs_strong = strong_cost_per_m / avg_cost
        sweep.append(
            {
                "strong_call_pct": pct,
                "pgr": round(pgr, 4),
                "avg_quality": round(routed_quality, 4),
                "cost_saving_vs_strong_x": round(saving_vs_strong, 2),
            }
        )
        if pct > 0:
            pgr_points.append(pgr)

    apgr = sum(pgr_points) / len(pgr_points)

    # Fine-grained CPT(50%) and CPT(80%)
    cpt_50 = 100.0
    cpt_80 = 100.0
    cum_strong = 0.0
    total_weak = sum(q["q_weak"] for q in ranked)
    cum_weak_removed = 0.0
    for idx, q in enumerate(ranked, start=1):
        cum_strong += q["q_strong"]
        cum_weak_removed += q["q_weak"]
        cur_q = (cum_strong + (total_weak - cum_weak_removed)) / n
        cur_pgr = (cur_q - r_weak) / gap if gap > 0 else 0.0
        pct_calls = 100.0 * idx / n
        if cpt_50 == 100.0 and cur_pgr >= 0.50:
            cpt_50 = pct_calls
        if cpt_80 == 100.0 and cur_pgr >= 0.80:
            cpt_80 = pct_calls
            break

    cost_50 = (cpt_50 / 100.0) * strong_cost_per_m + (1.0 - cpt_50 / 100.0) * weak_cost_per_m
    cost_80 = (cpt_80 / 100.0) * strong_cost_per_m + (1.0 - cpt_80 / 100.0) * weak_cost_per_m

    return {
        "apgr": round(apgr, 4),
        "apgr_vs_random_pct": round((apgr - 0.50) / 0.50 * 100.0, 2),
        "cpt_50_pct": round(cpt_50, 2),
        "cpt_80_pct": round(cpt_80, 2),
        "cost_saving_at_cpt50_x": round(strong_cost_per_m / cost_50, 2),
        "cost_saving_at_cpt80_x": round(strong_cost_per_m / cost_80, 2),
        "sweep": sweep,
    }


def simulate() -> dict[str, Any]:
    """Simulate RouteLLM binary routing across in-domain, OOD-shifted, and augmented regimes."""
    rng = random.Random(42)
    strong_cost_per_m = 24.70  # GPT-4 Appendix D
    weak_cost_per_m = 0.24  # Mixtral-8x7B Appendix D

    queries = []
    for _ in range(1000):
        # True query difficulty in [0, 1]
        difficulty = rng.random()
        # Strong model handles almost all queries; weak model degrades steeply on high difficulty
        q_strong = 0.93 - 0.08 * (difficulty ** 2)
        q_weak = 0.91 - 0.55 * (difficulty ** 2.2)

        # Regime 1: In-domain calibrated router (high correlation with true difficulty)
        s_in_domain = _sigmoid(6.0 * (difficulty - 0.5) + rng.gauss(0.0, 0.55))
        # Regime 2: OOD shifted router (spurious feature correlation -> worse than random, like GSM8K Arena-only)
        s_ood_shifted = _sigmoid(-1.4 * (difficulty - 0.5) + rng.gauss(0.0, 1.4))
        # Regime 3: OOD augmented with small in-domain golden/judge set (recovers positive APGR)
        s_ood_augmented = _sigmoid(2.6 * (difficulty - 0.5) + rng.gauss(0.0, 0.95))

        queries.append(
            {
                "q_strong": q_strong,
                "q_weak": q_weak,
                "s_in_domain": s_in_domain,
                "s_ood_shifted": s_ood_shifted,
                "s_ood_augmented": s_ood_augmented,
            }
        )

    in_domain = _evaluate_router(queries, "s_in_domain", strong_cost_per_m, weak_cost_per_m)
    ood_shifted = _evaluate_router(queries, "s_ood_shifted", strong_cost_per_m, weak_cost_per_m)
    ood_augmented = _evaluate_router(queries, "s_ood_augmented", strong_cost_per_m, weak_cost_per_m)

    return {
        "lab_id": "lab06_heterogeneous_routing_cascades",
        "slug": "06-heterogeneous-routing-and-cascades-routellm",
        "title": "RouteLLM Binary Threshold Sweep & OOD Distribution-Shift Penalty",
        "verified": True,
        "assumptions": {
            "num_queries": 1000,
            "strong_cost_per_m_usd": strong_cost_per_m,
            "weak_cost_per_m_usd": weak_cost_per_m,
            "random_baseline_apgr": 0.50,
        },
        "regimes": {
            "in_domain_calibrated": in_domain,
            "ood_shifted_unaugmented": ood_shifted,
            "ood_augmented_recovery": ood_augmented,
        },
        "metrics": {
            "in_domain_apgr": in_domain["apgr"],
            "in_domain_cpt50_pct": in_domain["cpt_50_pct"],
            "in_domain_cost_saving_cpt50_x": in_domain["cost_saving_at_cpt50_x"],
            "ood_shifted_apgr": ood_shifted["apgr"],
            "ood_augmented_apgr": ood_augmented["apgr"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
