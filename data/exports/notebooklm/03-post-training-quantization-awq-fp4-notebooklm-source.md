# small-language-models-production-serving-concepts-research — Post-Training Quantization: AWQ, INT4 & FP4

# Deep Survey 03: Post-Training Quantization — AWQ, INT4 & FP4

- **Theme Slug:** `03-post-training-quantization-awq-fp4`
- **Fundamental Limit:** `information`
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Primary Verified Sources:**
  - `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` (SHA-256: `1caf3363986e0594f8e4e063a98f94b0d705064b4d3916492923fde80cfa855e`, §1–4, Tables 1–3, Figures 2–3)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, §3.5.1, §4.5)

---

## 1. Core Engineering Question
Why does naive low-bit weight rounding destroy language model quality even though 99% of weights tolerate 3–4 bits—and how does activation-aware scaling protect the critical 1% without hardware-unfriendly mixed precision?

## 2. First-Principles Mechanism: Memory-Bound Decode & Salient Activation Channels
1. **Why weight-only quantization targets the real decode bottleneck (AWQ Figure 3):**
   - Generating 20 tokens on Llama-2-7B (RTX 4090) takes **310 ms** vs **10 ms** for a 200-token prefill.
   - Decode arithmetic intensity is **1 FLOP/Byte** in W16A16 (memory-bandwidth bound); W4A16 raises it **4×** to 4 FLOPs/Byte.
   - Weight reads exceed activation reads by **79×** in attention (134 MB vs 1.7 MB) and **1700×** in FFN layers (271 MB vs 0.2 MB).

2. **Why salient weights must be chosen by activations, not weight norms (AWQ §3.1, Table 1):**
   - For a linear layer `y = w x`, quantization error is `Err(Q(w) x) = Delta * RoundErr(w / Delta) * x`, where `Delta = max(|w|) / (2^(N-1))` and `RoundErr ~ 0.25`.
   - Even a small rounding error in `w` gets **multiplied by `x`**. Channels carrying large input activation magnitudes `|x|` amplify rounding noise into large output errors.
   - Keeping just **1%** of channels in FP16 selected by **activation magnitude** reduces OPT-6.7B INT3-g128 WikiText-2 perplexity from **23.54** (RTN) to **11.39** (vs 10.86 FP16). Selecting the top 1% by weight norm barely moves PPL (**22.37**), nearly identical to random selection (**24.23**).

3. **Hardware-friendly protection via per-channel scaling (AWQ §3.2, Eq. 2–5, Table 2–3):**
   - Mixed-precision (1% FP16 + 99% INT3/INT4) breaks coalesced SIMD/GPU memory layouts.
   - AWQ instead multiplies salient weight channel `w` by `s > 1` and divides input `x` by `s` (fused into the preceding layer): `Q(w * s) * (x / s)`.
   - Because scaling a small fraction of elements rarely increases the group maximum (`Delta' approx Delta`), the relative error on the salient channel shrinks by `(Delta' / Delta) * (1 / s)`.
   - On OPT-6.7B (Table 2): at `s = 2`, only **8.2%** of groups change `Delta` (`Delta'/Delta = 1.038`), cutting salient-channel error to **0.519×** and dropping PPL from 23.54 to **11.92**. Pushing to `s = 4` changes `Delta` in **21.2%** of groups (`Delta'/Delta = 1.213`), inflating non-salient error and raising PPL back to **12.36**.
   - AWQ searches a single parameter `alpha in [0, 1]` with `s = s_X^alpha` to minimize layer output MSE `||Q(W diag(s))(diag(s)^-1 X) - W X||`—requiring no backpropagation or second-order reconstruction, avoiding GPTQ's calibration-set overfitting.

## 3. Production Formats & Systems Integration
- **Measured edge acceleration (`TinyChat`, AWQ §1, §4):** Combines on-the-fly dequantization, 4-bit weight packing, and kernel fusion to achieve **3.2–3.3×** speedup over HuggingFace FP16 (e.g., 30 tok/s for a 13B model on an 8 GB laptop RTX 4070; Llama-2-70B on a 64 GB Jetson Orin).
- **Native 4-bit floating-point (`MXFP4` / `NVFP4`, `slm-survey-2501-05465.txt` §3.5.1, §4.5):** `gpt-oss-20b` ships MoE weights in `MXFP4` (fitting in 16 GB), and `Inkling 2 Mini` trains and serves expert weights in `NVFP4` (~20 GB footprint).
- **Sub-4-bit QAT frontier:** `BitNet b1.58 2B4T`, `ParetoQ` (learning transition between 2 and 3 bits), and `EdgeRazor` (1.58-bit Qwen3-0.6B shrunk from 1.11 GB to 0.19 GB with 15.16× faster decoding).

## 4. Failure Modes & Evidence Boundaries
- **Over-scaling non-salient channels:** Choosing `s` too large raises group max `Delta'`, destroying precision on the remaining 99% of channels (AWQ Table 2, `s=4`).
- **Reasoning-model sub-4-bit fragility:** A systematic study across 1.5B–70B reasoning models (`slm-survey-2501-05465.txt` §3.5.1) confirms **W8A8 and W4A16 are near-lossless**, whereas sub-4-bit widths carry significant accuracy risk that is **largest for smaller models and harder tasks**.
- **System realization gap:** Without fused dequantization kernels (`TinyChat`, `vLLM`, `TensorRT-LLM`), byte-alignment overhead prevents 4-bit weights from translating into wall-clock speedup.

---

# Post-Training Quantization: AWQ, INT4 & FP4

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** rounding, signal, scale, channel, bits

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does shrinking every model weight to three or four bits wreck answers unless you protect one tiny percent of channels?

Every weight error gets multiplied by the incoming signal passing through that channel. When a few channels carry huge signals, rough rounding in fewer bits turns tiny weight noise into broken outputs. Scaling those vital channels up before rounding keeps them sharp in uniform bits, unless you push the scale so high that every other channel loses detail.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** AWQ identifies the top 0.1%–1% salient weight channels using average input activation magnitudes (not weight norms) and applies a grid-searched per-channel scale s = s_X^alpha (fused inversely as 1/s into the prior layer) before uniform low-bit weight rounding.
2. **Why it helps:** Output error equals Delta * RoundErr * x, so channels with large activations x dominate total distortion; scaling w by s > 1 while dividing x by s shrinks salient-channel relative error by (Delta'/Delta) * (1/s) without mixed-precision memory fragmentation or calibration-set regression.
3. **Why that matters:** LLM decoding is memory-bandwidth bound with 79x–1700x more weight reads than activation reads, so preserving salient information inside uniform 4-bit weights lets fused kernels cut DRAM traffic ~4x and deliver 3.2–3.3x measured speedup on edge GPUs.
4. **Simple picture:** Before photocopying a contract on a coarse printer, you zoom in slightly on the tiny interest-rate clause so its digits stay readable, while shrinking the surrounding margin only enough that the rest of the page stays legible.
5. **What would disprove it:** Select the 1% protected channels by weight L2-norm instead of activation magnitude on INT3-g128 OPT-6.7B, or push the scale factor to s=4; if weight-norm selection matches activation-based selection or s=4 beats s=2, the mechanism is wrong.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A sound engineer boosts a quiet vocal mic before recording onto a low-bit cassette and turns the playback knob down by the same factor, keeping tape hiss away from the voice.
- **Where the analogy breaks:** Boosting one audio track does not alter the bit grid of neighboring tracks, whereas boosting a salient weight channel inside a shared 128-weight group can raise the group maximum Delta' and add rounding noise to non-salient channels.
- **Boundary / counterexample:** Over-scaling (e.g., s=4 on OPT-6.7B) enlarges group max Delta' in 21.2% of groups and degrades non-salient channels; additionally, sub-4-bit precision (<=3 bits) carries substantial accuracy risk on small reasoning models and hard multi-step tasks.
- **Transfer puzzle:** An edge-AI engineer compresses a 7B model to 3 bits by sorting weight columns by largest weight norm and multiplying the top 1% by a fixed factor of 8 before rounding. *Predict why accuracy will still collapse and name the two corrections required.*
  - *Strong answer:* Predicts two failures: weight norm misses high-activation salient channels, and a fixed scale of 8 inflates group max Delta' across blocks and ruins non-salient channels; fixes by ranking channels via activation magnitude and grid-searching alpha in [0, 1] to balance salient vs non-salient MSE.
  - *Common misconception:* Believes the largest-magnitude weights are always the most important weights to protect during low-bit rounding.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Activation-aware Weight Quantization (AWQ)** (choosing which channels to scale up before rounding by measuring live input signal size instead of weight size), **W4A16 Weight-Only Quantization** (storing weights in 4 bits while keeping live signals in 16 bits to cut memory traffic during token generation), **Group-Wise Quantization Scaler (Delta)** (the step size set by the largest weight in a 128-weight block), **MXFP4 / NVFP4** (native 4-bit floating-point storage formats that fit 20B–26B sparse models inside 16–20 GB of memory)
- **Source:** `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` (SHA-256: `1caf3363986e0594…`)
- **What proof does not establish:** AWQ's W4A16/INT3 language-modeling perplexity recovery does not guarantee lossless sub-4-bit reasoning accuracy on long chain-of-thought SLMs, nor does it yield speedup without fused dequantization kernels.
