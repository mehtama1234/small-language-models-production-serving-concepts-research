# Speculative Drafting with SLMs & EAGLE-3

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** guess, check, wait, clues, match

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a tiny helper guess several words ahead so a giant model writes up to six times faster without changing a single final answer?

Normally a big model must wait to read all its weights just to pick one next word. A fast helper writes several words as a guess using deep clues from the big model, and the big model runs one parallel check to keep every exact match. Speed gains vanish whenever the helper stops matching the big model's choices.

## 5-Rung Why-Ladder (Fundamental Limit: `feedback_or_delay`)
1. **What changed:** EAGLE-3 drops the feature-prediction loss constraint used in EAGLE/EAGLE-2, fuses low-, mid-, and high-layer target hidden states into the drafter, and runs multi-step rollout during training ('training-time test') so the draft head predicts tokens directly.
2. **Why it helps:** Removing the feature-matching constraint stops choking draft expressiveness as training data grows, multi-layer clues give the drafter context beyond the immediate next token, and feeding the drafter's own step-1 outputs back during training eliminates train-to-test rollout drift.
3. **Why that matters:** Serial autoregressive decoding pays a full target-model weight-read delay per token; raising multi-step draft acceptance length amortizes one target-model verification pass across multiple accepted tokens, cutting feedback_or_delay up to 6.5x at batch 1 and raising throughput 1.38x at batch 64.
4. **Simple picture:** A junior clerk drafts the next five words of a judge's ruling using notes from the whole case file, and the judge approves all five in one glance instead of dictating word by word.
5. **What would disprove it:** Scale training data 8x for EAGLE-2 (with feature loss), EAGLE without feature loss (no training-time test), and EAGLE-3; if EAGLE-3 fails to increase step-2 acceptance rate (1-alpha) or fails to beat EAGLE-2's accept length as data scales, the explanation fails.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A fast typist predicts the rest of a colleague's email sentence so the colleague can hit Tab once to accept four words instead of typing each keystroke one by one.
- **Where the analogy breaks:** Autocomplete can subtly change what a human would have written, whereas lossless speculative verification uses rejection sampling to guarantee the exact same probability distribution as the target model alone.
- **Boundary / counterexample:** When domain shift or high temperature lowers per-token acceptance rate toward zero, or when very large compute-bound batches leave no spare FLOPs for tree verification, speculative drafting adds overhead instead of speedup.
- **Transfer puzzle:** A serving team removes the feature-reconstruction loss from their EAGLE-style drafter and trains it on 8x more logs using only single-step teacher-forced inputs. *Predict what happens to step-1 vs step-2 draft acceptance rates at inference time, and name the missing training change.*
  - *Strong answer:* Predicts step-1 acceptance (0-alpha) rises while step-2 acceptance (1-alpha) collapses due to input distribution drift from unconstrained draft outputs; names training-time test (multi-step rollout feedback during training) plus multi-layer feature fusion.
  - *Common misconception:* Assumes 8x more training data and removing the feature constraint will automatically improve all draft steps.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Lossless Speculative Sampling** (letting a small helper guess ahead and running one parallel check that guarantees an exact match to the target distribution), **Training-Time Test** (feeding the drafter's own multi-step guesses back into itself during training so step-2 inputs match live inference), **Multi-Layer Feature Fusion** (combining low, middle, and high internal clues from the target model instead of only its final layer), **Dynamic Draft Tree & Tree Attention** (pruning low-confidence guess branches and checking surviving branches together in one target pass)
- **Source:** `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt` (SHA-256: `a60df2c2155c0220…`)
- **What proof does not establish:** EAGLE-3 requires access to target-model internal hidden states and target-specific draft training; its reported SGLang batch-64 gain does not imply unbounded speedup at arbitrarily large compute-saturated batch sizes.
