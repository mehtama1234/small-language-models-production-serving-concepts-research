#!/usr/bin/env python3
"""Lab 02: Knowledge Distillation & Plurality-Filtered Synthetic Data (Pure-Stdlib Zero-GPU Lab).

Simulates Phi-4 style plurality filtering + execution verification on a pool of organic
seed problems of varying difficulty, measuring retained signal quality vs raw single-pass
teacher imitation and illustrating the small-student factual-capacity boundary.
"""
from __future__ import annotations

import json
import random


def simulate() -> dict:
    rng = random.Random(42)
    num_problems = 2000
    k_samples = 5

    # Each organic seed problem has an intrinsic teacher single-pass accuracy p in [0.05, 0.98]
    raw_correct = 0
    filtered_kept = 0
    filtered_correct = 0
    filtered_informative = 0  # medium difficulty (0.25 <= p <= 0.85)

    for _ in range(num_problems):
        # Mix of easy (35%), medium-hard reasoning (45%), and ambiguous/too-hard (20%)
        u = rng.random()
        if u < 0.35:
            p_true = rng.uniform(0.90, 0.99)
            informative = False
        elif u < 0.80:
            p_true = rng.uniform(0.35, 0.80)
            informative = True
        else:
            p_true = rng.uniform(0.05, 0.20)
            informative = False

        # Single-pass teacher imitation (1 sample per problem)
        if rng.random() < p_true:
            raw_correct += 1

        # Plurality-filtered sampling (k_samples independent draws;
        # discard unanimous easy 5/5 or inconsistent <=2/5 per Phi-4 §2.2)
        answers = []
        for _ in range(k_samples):
            if rng.random() < p_true:
                answers.append("CORRECT")
            else:
                # Wrong answers scatter across distinct error modes
                answers.append(f"WRONG_{rng.randint(1, 4)}")

        counts: dict[str, int] = {}
        for a in answers:
            counts[a] = counts.get(a, 0) + 1
        top_ans, top_cnt = max(counts.items(), key=lambda kv: kv[1])

        # Keep medium-difficulty items with clear plurality (3 or 4 out of 5)
        if 3 <= top_cnt <= 4:
            filtered_kept += 1
            if top_ans == "CORRECT":
                filtered_correct += 1
            if informative:
                filtered_informative += 1

    raw_acc = raw_correct / num_problems
    filtered_acc = filtered_correct / max(1, filtered_kept)
    informative_share = filtered_informative / max(1, filtered_kept)

    return {
        "lab_id": "lab02_knowledge_distillation_synthetic",
        "topic": "Knowledge Distillation & Synthetic Data",
        "fundamental_limit": "information",
        "metrics": {
            "seed_problems": num_problems,
            "samples_per_seed": k_samples,
            "single_pass_teacher_accuracy": round(raw_acc, 4),
            "plurality_filtered_kept_count": filtered_kept,
            "plurality_filtered_accuracy": round(filtered_acc, 4),
            "accuracy_gain_over_single_pass_pp": round((filtered_acc - raw_acc) * 100.0, 2),
            "medium_difficulty_signal_share": round(informative_share, 4),
        },
        "takeaway": (
            f"Plurality filtering (keeping 3–4/5 agreement and dropping unanimous-trivial or scattered-ambiguous items) "
            f"raises synthetic label accuracy from {raw_acc*100:.1f}% to {filtered_acc*100:.1f}% "
            f"(+{((filtered_acc - raw_acc)*100):.1f} pp) while concentrating {informative_share*100:.1f}% "
            f"of retained tokens on medium-difficulty reasoning seeds."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
