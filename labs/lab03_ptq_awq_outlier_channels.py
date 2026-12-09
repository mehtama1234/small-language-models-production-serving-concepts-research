#!/usr/bin/env python3
"""Lab 03: Activation-Aware Weight Quantization (AWQ) Outlier Channel Simulation.

Pure-stdlib deterministic verification of AWQ Eq. (1)-(5) (arXiv:2306.00978):
compares INT3-g128 round-to-nearest (RTN), weight-norm 1% FP16, activation-magnitude
1% FP16, AWQ grid-searched per-channel scaling (s = s_X^alpha), and over-scaling (s=4).
"""
from __future__ import annotations

import json
import math
import random


def quantize_group_int3(weights: list[float], group_size: int = 128) -> tuple[list[float], list[float]]:
    """Symmetric 3-bit group quantization: Q(w) = Delta * round(w / Delta), max int = 3."""
    q_weights: list[float] = []
    deltas: list[float] = []
    qmax = 3  # signed 3-bit symmetric levels {-3, -2, -1, 0, 1, 2, 3}
    for i in range(0, len(weights), group_size):
        grp = weights[i : i + group_size]
        amax = max(abs(v) for v in grp) or 1e-8
        delta = amax / qmax
        deltas.append(delta)
        for v in grp:
            q = max(-qmax, min(qmax, round(v / delta)))
            q_weights.append(q * delta)
    return q_weights, deltas


def layer_mse(w_ref: list[list[float]], w_hat: list[list[float]], x_batch: list[list[float]]) -> float:
    total_sq = 0.0
    count = 0
    for x in x_batch:
        for row_ref, row_hat in zip(w_ref, w_hat):
            y_ref = sum(a * b for a, b in zip(row_ref, x))
            y_hat = sum(a * b for a, b in zip(row_hat, x))
            diff = y_ref - y_hat
            total_sq += diff * diff
            count += 1
    return total_sq / count


def simulate() -> dict:
    rng = random.Random(7)
    in_dim = 256
    out_dim = 32
    batch_size = 24
    group_size = 128

    # Construct weights with modest normal spread
    W = [[rng.gauss(0.0, 0.35) for _ in range(in_dim)] for _ in range(out_dim)]

    # 1% salient activation channels (~3 channels out of 256) have 12x larger activation magnitude
    salient_idx = {17, 103, 211}
    X = []
    for _ in range(batch_size):
        row = []
        for c in range(in_dim):
            scale = 12.0 if c in salient_idx else 1.0
            row.append(rng.gauss(0.0, scale))
        X.append(row)

    # Compute average activation magnitude per channel s_X
    s_x = [sum(abs(x[c]) for x in X) / batch_size for c in range(in_dim)]
    act_top_1pct = set(sorted(range(in_dim), key=lambda c: s_x[c], reverse=True)[:3])

    # Compute weight L2 norm per input channel
    w_norm = [math.sqrt(sum(W[r][c] ** 2 for r in range(out_dim))) for c in range(in_dim)]
    w_top_1pct = set(sorted(range(in_dim), key=lambda c: w_norm[c], reverse=True)[:3])

    # 1. Baseline RTN (INT3-g128)
    W_rtn = [quantize_group_int3(row, group_size)[0] for row in W]
    mse_rtn = layer_mse(W, W_rtn, X)

    # 2. Mixed-precision 1% FP16 chosen by weight norm
    W_wnorm = []
    for r in range(out_dim):
        q_row = list(W_rtn[r])
        for c in w_top_1pct:
            q_row[c] = W[r][c]
        W_wnorm.append(q_row)
    mse_wnorm = layer_mse(W, W_wnorm, X)

    # 3. Mixed-precision 1% FP16 chosen by activation magnitude
    W_act1pct = []
    for r in range(out_dim):
        q_row = list(W_rtn[r])
        for c in act_top_1pct:
            q_row[c] = W[r][c]
        W_act1pct.append(q_row)
    mse_act1pct = layer_mse(W, W_act1pct, X)

    # 4. AWQ per-channel scaling grid search: s = (s_X / mean(s_X))^alpha, alpha in [0, 1]
    mean_sx = sum(s_x) / len(s_x)
    best_alpha = 0.0
    best_awq_mse = mse_rtn
    for step in range(21):
        alpha = step / 20.0
        scales = [(v / mean_sx) ** alpha for v in s_x]
        W_scaled_q = []
        for r in range(out_dim):
            scaled_row = [W[r][c] * scales[c] for c in range(in_dim)]
            q_row, _ = quantize_group_int3(scaled_row, group_size)
            W_scaled_q.append([q_row[c] / scales[c] for c in range(in_dim)])
        m = layer_mse(W, W_scaled_q, X)
        if m < best_awq_mse:
            best_awq_mse = m
            best_alpha = alpha

    # 5. Over-scaling salient channels by s=6.0 (inflates group max Delta' for non-salient channels)
    over_scales = [6.0 if c in act_top_1pct else 1.0 for c in range(in_dim)]
    W_over = []
    delta_changed = 0
    total_groups = 0
    for r in range(out_dim):
        _, d_orig = quantize_group_int3(W[r], group_size)
        scaled_row = [W[r][c] * over_scales[c] for c in range(in_dim)]
        q_row, d_new = quantize_group_int3(scaled_row, group_size)
        for a, b in zip(d_orig, d_new):
            total_groups += 1
            if b > a * 1.001:
                delta_changed += 1
        W_over.append([q_row[c] / over_scales[c] for c in range(in_dim)])
    mse_overscale = layer_mse(W, W_over, X)

    return {
        "lab_id": "lab03_ptq_awq_outlier_channels",
        "topic": "Post-Training Quantization: AWQ, INT4 & FP4",
        "fundamental_limit": "information",
        "metrics": {
            "rtn_int3_mse": round(mse_rtn, 4),
            "weight_norm_1pct_fp16_mse": round(mse_wnorm, 4),
            "activation_1pct_fp16_mse": round(mse_act1pct, 4),
            "awq_best_alpha": round(best_alpha, 2),
            "awq_uniform_int3_mse": round(best_awq_mse, 4),
            "overscale_s6_mse": round(mse_overscale, 4),
            "overscale_groups_changing_delta_pct": round(100.0 * delta_changed / total_groups, 1),
            "awq_mse_reduction_vs_rtn_x": round(mse_rtn / max(1e-9, best_awq_mse), 2),
        },
        "takeaway": (
            f"Protecting 1% channels by weight norm barely reduces INT3 MSE ({mse_rtn:.2f} -> {mse_wnorm:.2f}), "
            f"whereas uniform INT3 AWQ per-channel scaling (alpha={best_alpha:.2f}) cuts MSE {mse_rtn / best_awq_mse:.1f}x "
            f"to {best_awq_mse:.2f} without mixed-precision hardware; over-scaling (s=6) inflates group max Delta in "
            f"{100.0 * delta_changed / total_groups:.1f}% of groups and degrades MSE back to {mse_overscale:.2f}."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
