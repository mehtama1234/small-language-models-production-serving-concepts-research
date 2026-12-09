# Speculative Drafting with SLMs & EAGLE-3 — Clean Companion Writeup

> **Domain:** `small-language-models-production-serving-concepts-research` · **Fundamental Limit:** `feedback_or_delay` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** How can a tiny helper guess several words ahead so a giant model writes up to six times faster without changing a single final answer?

Normally a big model must wait to read all its weights just to pick one next word. A fast helper writes several words as a guess using deep clues from the big model, and the big model runs one parallel check to keep every exact match. Speed gains vanish whenever the helper stops matching the big model's choices.

## 2. 5-Rung Why-Ladder
1. **What changed:** EAGLE-3 drops the feature-prediction loss constraint used in EAGLE/EAGLE-2, fuses low-, mid-, and high-layer target hidden states into the drafter, and runs multi-step rollout during training ('training-time test') so the draft head predicts tokens directly.
2. **Why it helps:** Removing the feature-matching constraint stops choking draft expressiveness as training data grows, multi-layer clues give the drafter context beyond the immediate next token, and feeding the drafter's own step-1 outputs back during training eliminates train-to-test rollout drift.
3. **Why that matters:** Serial autoregressive decoding pays a full target-model weight-read delay per token; raising multi-step draft acceptance length amortizes one target-model verification pass across multiple accepted tokens, cutting feedback_or_delay up to 6.5x at batch 1 and raising throughput 1.38x at batch 64.
4. **Simple picture:** A junior clerk drafts the next five words of a judge's ruling using notes from the whole case file, and the judge approves all five in one glance instead of dictating word by word.
5. **What would disprove it:** Scale training data 8x for EAGLE-2 (with feature loss), EAGLE without feature loss (no training-time test), and EAGLE-3; if EAGLE-3 fails to increase step-2 acceptance rate (1-alpha) or fails to beat EAGLE-2's accept length as data scales, the explanation fails.

## 3. Analogy & Where It Breaks
- **Familiar example:** A fast typist predicts the rest of a colleague's email sentence so the colleague can hit Tab once to accept four words instead of typing each keystroke one by one.
- **Where it breaks:** Autocomplete can subtly change what a human would have written, whereas lossless speculative verification uses rejection sampling to guarantee the exact same probability distribution as the target model alone.

## 4. Active-Recall Transfer Check
- **Scenario:** A serving team removes the feature-reconstruction loss from their EAGLE-style drafter and trains it on 8x more logs using only single-step teacher-forced inputs.
- **Question:** *Predict what happens to step-1 vs step-2 draft acceptance rates at inference time, and name the missing training change.*
- **Strong answer:** Predicts step-1 acceptance (0-alpha) rises while step-2 acceptance (1-alpha) collapses due to input distribution drift from unconstrained draft outputs; names training-time test (multi-step rollout feedback during training) plus multi-layer feature fusion.
- **Common misconception:** Assumes 8x more training data and removing the feature constraint will automatically improve all draft steps.
