#!/usr/bin/env python3
"""Lab 04: Speculative Drafting with SLMs & EAGLE-3 Scaling (Pure-Stdlib Zero-GPU Lab).

Models expected accepted tokens per verification pass and end-to-end speedup across
data scales (1x -> 8x) for EAGLE-2 (feature-loss plateau), naive l_fea removal
(step-2 rollout drift collapse), and EAGLE-3 (multi-layer fusion + training-time test),
plus batch-size overhead scaling.
"""
from __future__ import annotations

import json
import math


def expected_accepted_tokens(step_alphas: list[float]) -> float:
    """Exact expected tokens emitted per verify pass (including the guaranteed bonus/corrected token)."""
    # Probability of accepting at least i draft tokens is prod_{j<i} alpha_j
    total = 1.0  # target model always emits at least 1 verified/resampled token
    surv = 1.0
    for a in step_alphas:
        surv *= a
        total += surv
    return total


def net_speedup(accept_len: float, draft_steps: int, draft_to_target_cost: float, verify_overhead: float = 1.05) -> float:
    """Wall-clock speedup = accepted_tokens / (draft_steps * c_draft + verify_overhead)."""
    step_cost = draft_steps * draft_to_target_cost + verify_overhead
    return accept_len / step_cost


def simulate() -> dict:
    draft_steps = 6
    c_draft = 0.04  # Lightweight 1-layer EAGLE drafter relative to target verify pass

    # 1x vs 8x training data scale per-step acceptance profiles grounded in EAGLE-3 Fig. 1 & Fig. 4:
    # - EAGLE-2: feature-prediction constraint causes flat scaling from 1x to 8x data
    eagle2_1x = [0.74, 0.69, 0.65, 0.61, 0.58, 0.55]
    eagle2_8x = [0.75, 0.70, 0.66, 0.62, 0.59, 0.56]

    # - Naive l_fea removal (no training-time test): step-1 (0-alpha) improves to 0.80,
    #   but step-2 (1-alpha) collapses to 0.25 due to train/test input drift
    no_fea_8x = [0.80, 0.25, 0.20, 0.18, 0.15, 0.15]

    # - EAGLE-3 (multi-layer fusion + training-time test): scales cleanly from 1x to 8x data
    eagle3_1x = [0.78, 0.74, 0.70, 0.67, 0.64, 0.61]
    eagle3_8x = [0.86, 0.83, 0.80, 0.78, 0.75, 0.73]

    acc_e2_1x = expected_accepted_tokens(eagle2_1x)
    acc_e2_8x = expected_accepted_tokens(eagle2_8x)
    acc_nofea_8x = expected_accepted_tokens(no_fea_8x)
    acc_e3_1x = expected_accepted_tokens(eagle3_1x)
    acc_e3_8x = expected_accepted_tokens(eagle3_8x)

    spd_e2_8x = net_speedup(acc_e2_8x, draft_steps, c_draft)
    spd_nofea_8x = net_speedup(acc_nofea_8x, draft_steps, c_draft)
    spd_e3_8x = net_speedup(acc_e3_8x, draft_steps, c_draft)

    # Large-batch (B=64) compute-bound regime: verification overhead rises because GPU is less memory-bound
    spd_e3_batch64 = net_speedup(acc_e3_8x, draft_steps, draft_to_target_cost=0.06, verify_overhead=2.60)
    # Domain-shift failure boundary: acceptance drops to 0.15 per step
    acc_shift = expected_accepted_tokens([0.15] * draft_steps)
    spd_shift = net_speedup(acc_shift, draft_steps, c_draft)

    return {
        "lab_id": "lab04_slm_speculative_eagle3",
        "topic": "Speculative Drafting with SLMs & EAGLE-3",
        "fundamental_limit": "feedback_or_delay",
        "metrics": {
            "eagle2_accept_len_1x_to_8x": [round(acc_e2_1x, 2), round(acc_e2_8x, 2)],
            "naive_no_fea_accept_len_8x": round(acc_nofea_8x, 2),
            "eagle3_accept_len_1x_to_8x": [round(acc_e3_1x, 2), round(acc_e3_8x, 2)],
            "eagle2_speedup_b1": round(spd_e2_8x, 2),
            "naive_no_fea_speedup_b1": round(spd_nofea_8x, 2),
            "eagle3_speedup_b1": round(spd_e3_8x, 2),
            "eagle3_over_eagle2_ratio": round(spd_e3_8x / spd_e2_8x, 2),
            "eagle3_throughput_gain_b64": round(spd_e3_batch64, 2),
            "domain_shift_speedup_failure": round(spd_shift, 2),
        },
        "takeaway": (
            f"Removing feature loss without training-time test stalls accept length at {acc_nofea_8x:.2f} "
            f"({spd_nofea_8x:.2f}x speedup) due to step-2 drift; EAGLE-3 scales accept length from "
            f"{acc_e3_1x:.2f} to {acc_e3_8x:.2f} ({spd_e3_8x:.2f}x at B=1, {spd_e3_batch64:.2f}x at B=64), "
            f"while severe domain shift drops speedup below 1.0x ({spd_shift:.2f}x)."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
