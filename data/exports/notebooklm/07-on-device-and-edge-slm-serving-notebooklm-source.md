# small-language-models-production-serving-concepts-research — On-Device and Edge SLM Serving

# Deep Survey 07: On-Device and Edge SLM Serving

- **Slug:** `07-on-device-and-edge-slm-serving`
- **Fundamental Limit:** `boundary_constraint`
- **Primary Pinned Sources:**
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (Subramanian, *Small Language Models (SLMs) Can Still Pack a Punch: A Living Survey*, Edition 2026.4, arXiv:2501.05465v3, Sections 2.1.10, 2.1.12, 2.1.14, 3.5.1, 4.5 — `selected_sections_read`)
  - `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` (Lin et al., MIT / NVIDIA, *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*, MLSys 2024, arXiv:2306.00978v6, Abstract & Section 1 — `selected_sections_read`)
- **Verification Lab:** `labs/lab07_edge_on_device_slm_serving.py`

---

## 1. Executive Summary & Physical Constraints

On-device and edge serving moves language model execution off cloud clusters onto smartphones, laptops, AI PCs, and embedded boards (such as an 8 GB, 15 W NVIDIA Jetson Orin Nano). This eliminates network round-trip latency, supports offline operation, and keeps private user data local (`awq-activation-aware-quantization-2306-00978.txt`, Section 1).

However, edge serving is governed by **hard physical boundary constraints** rather than peak FLOPs (`slm-survey-2501-05465.txt`, Sections 2.1.14 & 4.5):
1. **RAM / VRAM Ceiling:** A model cannot run interactively if its weights plus KV cache plus runtime overhead exceed available unified memory or GPU VRAM. For example, 16–24 GB accelerators set the practical ceiling for 20B–26B small-active MoE models only when weights are stored in 4-bit floating point (`MXFP4` / `NVFP4`).
2. **Memory Bandwidth Ceiling (Decode):** Autoregressive single-user decoding reads the entire active weight footprint from memory once per generated token. Token generation rate is therefore bounded by $\text{tok/s} \le \frac{\text{Memory Bandwidth}}{\text{Active Weight Bytes} + \text{KV Read Bytes}}$.
3. **Thermal & Power Ceiling:** Sustained edge workloads hit thermal throttling well before peak theoretical throughput is maintained.

---

## 2. Primary Source Evidence

### 2.1 Quantization & Memory Compression
- **AWQ + TinyChat (`awq-activation-aware-quantization-2306-00978.txt`, Abstract & Section 1):** Protecting just **0.1%–1%** of salient weight channels—identified via activation magnitudes rather than weight magnitudes—via per-channel scaling preserves accuracy under 4-bit weight-only quantization without backpropagation or calibration-set overfitting. Paired with TinyChat (on-the-fly dequantization, platform-aware 4-bit packing, and kernel fusion), AWQ achieves **3–4×** speedup over HuggingFace FP16 on desktop and mobile GPUs and runs on an **8 GB / 15 W** Jetson Orin Nano.
- **Sub-4-Bit & 4-Bit Native Formats (`slm-survey-2501-05465.txt`, Section 3.5.1):**
  - *BitNet b1.58 2B4T:* Open native 1.58-bit (ternary) 2B model trained on 4T tokens; BitNet Distillation yields up to **10×** memory savings and **2.65×** faster CPU inference.
  - *EdgeRazor:* Mixed-precision quantization + layer-adaptive distillation shrinks a 1.58-bit Qwen3-0.6B from **1.11 GB to 0.19 GB** with **15.16×** faster decoding.
  - *Reasoning Sensitivity Caveat:* A systematic study of 1.5B–70B reasoning models finds **W8A8** and **W4A16** near lossless, while lower bit-widths carry significant accuracy risk that is largest for smaller models and harder tasks.
  - *4-Bit MoE Footprints:* `gpt-oss-20b` (21B total, 3.6B active) ships in MXFP4 to fit in **16 GB**; `Inkling 2 Mini` (26.4B total, 3.4B active) uses NVFP4 for a **~20 GB** footprint.

### 2.2 Architecture Co-Design for Edge Memory & KV Cache
Because KV cache grows linearly with context length in pure attention transformers, recent on-device SLMs co-design attention and state-space / convolutional layers (`slm-survey-2501-05465.txt`, Sections 2.1.10, 2.1.11, 2.1.12, 4.5):
- **Olmicro (275M–2.7B):** 80% Gated DeltaNet + 20% full attention; at a **64K-token context**, its 2.7B model needs **1.55 GiB** of memory versus **7.50 GiB** for an all-attention model.
- **Gemma 3n:** Memory footprints as low as **2 GB (E2B)** and **3 GB (E4B)**.
- **Apple Foundation Models (2025 & 2026):** ~3B on-device model using KV-cache sharing and 2-bit QAT; 2026 Foundation Models 3 adds a sparse 20B model activating 1B–4B parameters per token and loading experts from flash storage on demand.
- **SmallThinker (4B-A0.6B):** Designed for CPU + SSD-backed inference, exceeding **20 tokens/s** on consumer CPUs at 4-bit precision with **~1 GB** memory.
- **LFM2 / LFM3 & MobileLLM-Pro / Flash:** LFM2 mixes gated short convolutions with a few GQA blocks for up to **2×** faster CPU prefill and decode; MobileLLM-Pro (1B) supports 128K context with minor 4-bit regressions; MobileLLM-Flash (350M–1.4B) uses hardware-in-the-loop architecture search for standard mobile runtimes without custom kernels.

### 2.3 Real-World Hardware Measurements: Thermal Throttling & NPU Pitfalls
Section 4.5 of `slm-survey-2501-05465.txt` highlights three empirical findings showing that hardware behavior—not benchmark accuracy—often limits edge deployments:
1. **Thermal Throttling on Smartphones:** Benchmarking 4-bit `Qwen2.5-1.5B` across a Raspberry Pi 5 + NPU, two flagship phones, and a laptop GPU showed thermal management is the binding constraint on phones, with an **iPhone 16 Pro losing nearly half its throughput within two iterations**.
2. **NPU Offloading Is Not Automatically Faster:** Stage-level profiling shows CPUs outperform mobile NPUs in prefill by up to **1.6×**, NPUs deliver only **1.05–1.2×** speedup in decode, and aggressive NPU offloading can **increase energy use by up to 51%**.
3. **Runtime Framework Gaps:** A cross-framework study attributes up to **10×** efficiency gaps on mobile NPUs purely to the inference runtime stack, whereas well-utilized NPU matrix units can accelerate parallel test-time scaling (up to **19.0×** faster mixed-precision GEMM).

---

## 3. Failure Modes & Scope Limits

1. **Peak vs. Sustained Throughput Illusion:** Reporting cold-start peak tok/s hides thermal throttling (50% drop within two turns on phones) and battery drain.
2. **Total vs. Active Parameters on MoE:** Small-active MoE models (e.g., 21B total / 3.6B active) have SLM-like decode compute but require LLM-sized RAM (16–20 GB even in 4-bit) unless experts are streamed from flash storage—which introduces flash read latency.
3. **KV-Cache OOM at Long Context:** Even if INT4 weights fit comfortably in 8 GB RAM, an all-attention 7B model's KV cache can exhaust remaining memory at long contexts unless GQA, KV quantization, or hybrid SSM/DeltaNet layers are used.
4. **Accuracy Cliff Below 4 Bits:** Reasoning tasks degrade sharply below W4A16 on smaller models; sub-4-bit compression requires task-specific QAT or distillation rather than generic PTQ.

---

## 4. Verification Lab Connection

`labs/lab07_edge_on_device_slm_serving.py` computes exact weight bytes (FP16 vs. INT4), KV-cache memory growth, maximum feasible context length, memory-bandwidth-limited decode speed (tok/s), and thermally throttled sustained throughput across consumer edge targets (8 GB smartphone, 8 GB Jetson Orin Nano, 16 GB laptop unified memory, and 24 GB consumer GPU).

---

# On-Device and Edge SLM Serving

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** memory, bandwidth, heat, precision, ceiling

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does a small language model that looks tiny on paper still run out of memory or slow to a crawl after two turns on a smartphone?

Running a model directly on a phone or laptop hits three hard physical walls: total memory, memory bandwidth, and chip heat. Lowering weight precision and shrinking conversation history lets the model fit under the memory ceiling and stream faster. Even then, heat buildup forces phones to slow down sharply within just a couple of back-and-forth turns.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Co-design on-device small models with 4-bit or lower-bit weight quantization (such as AWQ, MXFP4, or ternary weights), hybrid state-space or convolution layers that shrink attention cache growth, and hardware-aware runtimes instead of porting full-precision all-attention transformers.
2. **Why it helps:** Packing each weight into 4 bits cuts memory footprint and per-token memory reads by roughly 4 times, while replacing most full-attention layers with state-space or short-convolution layers prevents the conversation cache from ballooning at long context lengths.
3. **Why that matters:** It directly respects the hard physical boundary constraints of consumer devices—fixed 8 to 24 GB RAM ceilings, finite memory bandwidth per generated token, and strict thermal envelopes that throttle sustained mobile speed by nearly half within two iterations.
4. **Simple picture:** Cooking a multi-course meal in a tiny camper van kitchen: even if you shrink the ingredients to fit the mini-fridge, the narrow counter limits how fast you can plate dishes, and the small stove overheats if you run it nonstop.
5. **What would disprove it:** Measure sustained tokens per second, peak RAM, and energy across ten consecutive long-context turns on a target smartphone or 8 GB edge board; if throughput drops by 50% due to thermal throttling or memory overflows before target context length, cold-start benchmark claims do not hold in deployment.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Streaming high-definition video on a phone over a metered cellular plan while the phone sits in direct sunlight: storage, pipe speed, and heat each impose a separate hard stop.
- **Where the analogy breaks:** Video streaming can drop resolution smoothly when the network slows, whereas exceeding device RAM crashes the language model outright and aggressive sub-4-bit compression causes abrupt reasoning errors.
- **Boundary / counterexample:** Sub-4-bit quantization degrades reasoning accuracy sharply on smaller models, sparse mixture-of-experts models still hit RAM ceilings via total stored weights unless streamed from flash, and mobile NPU offloading can increase energy use by up to 51% while trailing CPUs in prefill.
- **Transfer puzzle:** An automotive team wants to run a 20B sparse mixture-of-experts model (3B active parameters per token) in 16-bit precision inside a car dashboard module that has 12 GB of total RAM available for AI. *Predict whether the model will boot and run, explain which boundary constraint stops it despite having only 3B active parameters, and name two architectural or precision changes that could make it fit.*
  - *Strong answer:* Predicts an immediate out-of-memory failure because all 20B total weights (~40 GB in 16-bit) must be stored even though only 3B activate per token, and names 4-bit weight quantization (MXFP4/INT4, ~10 GB) plus on-demand flash streaming or switching to a smaller dense/hybrid model with bounded KV cache.
  - *Common misconception:* Assumes that because only 3B parameters are active per token, the model only needs ~6 GB of RAM in 16-bit precision and will easily fit inside 12 GB.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Activation-Aware Weight Quantization (AWQ)** (4-bit weight compression that protects the top 0.1%-1% salient channels using activation magnitudes), **KV-Cache Memory Footprint** (the growing workspace memory needed to store prior conversation tokens during generation), **Hybrid SSM / Gated DeltaNet Architecture** (replacing most full-attention layers with fixed-state layers so 64K-token context fits in ~1.55 GiB instead of ~7.50 GiB), **Thermal Throttling** (chip heat buildup forcing a smartphone to lose nearly half its sustained token speed within two iterations)
- **Source:** `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792…`)
- **What proof does not establish:** Hardware measurements cited in Section 4.5 (iPhone 16 Pro throttling, NPU vs. CPU prefill/decode ratios, and 10x framework gaps) are reported from individual empirical studies on specific chips and models (such as 4-bit Qwen2.5-1.5B) rather than a uniform controlled benchmark across all edge devices.
