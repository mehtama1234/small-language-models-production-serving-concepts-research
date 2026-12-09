# Post-Training Quantization: AWQ, INT4 & FP4 — Clean Companion Writeup

> **Domain:** `small-language-models-production-serving-concepts-research` · **Fundamental Limit:** `information` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why does shrinking every model weight to three or four bits wreck answers unless you protect one tiny percent of channels?

Every weight error gets multiplied by the incoming signal passing through that channel. When a few channels carry huge signals, rough rounding in fewer bits turns tiny weight noise into broken outputs. Scaling those vital channels up before rounding keeps them sharp in uniform bits, unless you push the scale so high that every other channel loses detail.

## 2. 5-Rung Why-Ladder
1. **What changed:** AWQ identifies the top 0.1%–1% salient weight channels using average input activation magnitudes (not weight norms) and applies a grid-searched per-channel scale s = s_X^alpha (fused inversely as 1/s into the prior layer) before uniform low-bit weight rounding.
2. **Why it helps:** Output error equals Delta * RoundErr * x, so channels with large activations x dominate total distortion; scaling w by s > 1 while dividing x by s shrinks salient-channel relative error by (Delta'/Delta) * (1/s) without mixed-precision memory fragmentation or calibration-set regression.
3. **Why that matters:** LLM decoding is memory-bandwidth bound with 79x–1700x more weight reads than activation reads, so preserving salient information inside uniform 4-bit weights lets fused kernels cut DRAM traffic ~4x and deliver 3.2–3.3x measured speedup on edge GPUs.
4. **Simple picture:** Before photocopying a contract on a coarse printer, you zoom in slightly on the tiny interest-rate clause so its digits stay readable, while shrinking the surrounding margin only enough that the rest of the page stays legible.
5. **What would disprove it:** Select the 1% protected channels by weight L2-norm instead of activation magnitude on INT3-g128 OPT-6.7B, or push the scale factor to s=4; if weight-norm selection matches activation-based selection or s=4 beats s=2, the mechanism is wrong.

## 3. Analogy & Where It Breaks
- **Familiar example:** A sound engineer boosts a quiet vocal mic before recording onto a low-bit cassette and turns the playback knob down by the same factor, keeping tape hiss away from the voice.
- **Where it breaks:** Boosting one audio track does not alter the bit grid of neighboring tracks, whereas boosting a salient weight channel inside a shared 128-weight group can raise the group maximum Delta' and add rounding noise to non-salient channels.

## 4. Active-Recall Transfer Check
- **Scenario:** An edge-AI engineer compresses a 7B model to 3 bits by sorting weight columns by largest weight norm and multiplying the top 1% by a fixed factor of 8 before rounding.
- **Question:** *Predict why accuracy will still collapse and name the two corrections required.*
- **Strong answer:** Predicts two failures: weight norm misses high-activation salient channels, and a fixed scale of 8 inflates group max Delta' across blocks and ruins non-salient channels; fixes by ranking channels via activation magnitude and grid-searching alpha in [0, 1] to balance salient vs non-salient MSE.
- **Common misconception:** Believes the largest-magnitude weights are always the most important weights to protect during low-bit rounding.
