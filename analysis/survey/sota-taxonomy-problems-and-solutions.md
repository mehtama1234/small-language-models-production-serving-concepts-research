# SOTA Taxonomy: Topics, Subtopics, Research Problems & Solution Approaches (Small Language Models & Production Serving, 2025–2026)

- **Repository:** `small-language-models-production-serving-concepts-research`
- **Structured Machine Map:** [`analysis/survey/sota-map.json`](sota-map.json) (`8 Topics × 4 Subtopics = 32 Subtopics`)
- **Review Status:** `draft_awaiting_meaning_review`
- **Claims Allowed:** `false`
- **Inspection Scope:** `selected_sections_read` across all 7 SHA-256 pinned arXiv sources in `raw-material/auto-ingested/`, 6 frontier syntheses in `raw-material/frontier-sources/`, and 8 deterministic Zero-GPU verification labs in `data/exports/lab-verification-results.json`.

> **Plain-Language & Evidence Rule:** Every solution approach below is paired with the exact physical, memory, data, latency, or economic bottleneck it fixes—and the exact condition where it still breaks. No benchmark numbers or claims are invented outside the verified local corpus.

---

## Executive 8-Topic × 4-Subtopic Map (32 Subtopics)

| # | Topic | Fundamental Limit | 4 Covered Subtopics |
|---|---|---|---|
| 1 | **Compact & Hybrid SLM Architectures** | `sample_support` | Over-training past Chinchilla · GQA & Sliding-Window Attention · Hybrid Mamba/SSM-Transformer layers · Long-context KV-cache compression |
| 2 | **Knowledge Distillation & Synthetic Data Curation** | `information` | Logit vs trajectory distillation · Phi-4 synthetic textbook pipelines · Plurality & verifier filtering · Avoiding student mode collapse & teacher bias |
| 3 | **Post-Training Quantization & Low-Bit Inference** | `information` | Activation outlier channels · AWQ per-channel scaling · GPTQ, SmoothQuant & rotation PTQ · FP4/INT4 hardware kernels & native 4-bit formats |
| 4 | **Speculative Drafting with SLMs** | `feedback_or_delay` | Target-distribution preservation · EAGLE-3 fused multi-layer feature drafting · Tree verification at high batch sizes · Domain-shift acceptance collapse |
| 5 | **SLMs for Agentic AI & Tool Use** | `incentive_or_proxy_gap` | NVIDIA `2506.02153` routine-invocation thesis · Trace-driven LLM-to-SLM conversion · Structured JSON & function calling · Fine-tuning breakeven & drift monitoring |
| 6 | **Heterogeneous Routing & Model Cascades** | `incentive_or_proxy_gap` | Pre-generation routing (RouteLLM) · Confidence-based cascading & verification · Cost-Performance Threshold calibration · OOD misrouting & preference augmentation |
| 7 | **On-Device & Edge SLM Serving** | `boundary_constraint` | Consumer RAM/VRAM ceilings & KV caps · `llama.cpp` & GGUF block quantization · Sparse & hybrid CPU-GPU execution · Mobile thermal throttling (sustained vs peak) |
| 8 | **Production SLM Unit Economics & SLOs** | `waiting_or_movement` | Single-GPU SLM vs multi-GPU LLM throughput · $/M-token unit economics & breakeven QPS · P99 TTFT/TPOT SLO enforcement · Self-hosted GPU fleet vs API crossover |

---

## 1. Compact & Hybrid SLM Architectures

- **Fundamental Limit:** `sample_support`
- **Core Why Question:** Why do 2025–2026 small models match much larger older models while cutting long-context memory by 4.8×–8.5×, and where do those layouts still hit a wall?

### 1.1 Over-training small models past Chinchilla
- **Research Problem:** Compute-optimal Chinchilla ratios stop training small models far too early for production serving, where inference runs millions of times after training finishes. Feeding a tiny model more raw web text also hits diminishing returns when token quality is low.
- **Solution Approaches:**
  - **Inference-aware over-training** on 11T–36T tokens (`SmolLM3-3B` on 11.2T tokens, `Nemotron Nano 2` 12B on 20T tokens, `Qwen3` 0.6B–14B on 36T tokens) to pack more capability into fewer serving parameters.
  - **Curated pretraining mixtures** (`Nemotron-CLIMB`, `MobileLLM-R1` using 2T curated tokens—11.7% of Qwen3's token budget) that trade raw web volume for denser reasoning and code coverage.
  - **Prune-then-distill pipelines** (`Ministral 3` Cascade Distillation from Mistral Small 3.1; `Nemotron Nano 2` pruned from 12B to 9B) instead of training every small size from scratch.
- **Open Gap (What Still Breaks):** Over-training shifts cost from serving back to pretraining and still cannot overcome hard capacity ceilings on broad factual recall; benchmark comparisons often pit heavily over-trained SLMs against older LLMs without holding token budget constant.
- **Local Sources:** `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/01-gemma4-ministral3-granite42-slm-landscape.md`

### 1.2 Grouped-Query & Sliding-Window Attention
- **Research Problem:** Standard multi-head attention (MHA) stores a separate key and value vector for every attention head at every token, causing KV-cache memory to explode at 128K–262K context (`64.0 GB` in Lab 01 uniform MHA) and crowding out batch size on 16–24 GB GPUs.
- **Solution Approaches:**
  - **Grouped-Query Attention (GQA)** sharing key-value heads across query groups (`Ministral 3 8B`: 32 query heads, 8 KV heads; `Granite 4.0 Micro`: 40 query heads, 8 KV heads), cutting 128K KV cache from `64.0 GB` to `17.0 GB` in Lab 01.
  - **Interleaved local sliding-window and global attention** (`Gemma 3 4B`: 5 local : 1 global at window 1024; `Gemma 4 E4B`: 35 local + 7 global layers at window 512), bounding KV growth on most layers.
  - **Periodic NoPE** (no positional encoding in every 4th layer, as in `SmolLM3-3B`) to stabilize long-context extrapolation without full global attention overhead.
- **Open Gap (What Still Breaks):** Uniform GQA alone still requires ~17 GB of KV cache at 128K context for a single request, and tight sliding windows can drop distant needle-in-a-haystack facts if global layers are too sparse.
- **Local Sources:** `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/01-gemma4-ministral3-granite42-slm-landscape.md`, `data/exports/lab-verification-results.json`

### 1.3 Hybrid Mamba/SSM-Transformer layers (Nemotron-Nano & Gemma-4)
- **Research Problem:** Pure Transformer attention grows linearly in KV memory with sequence length, while pure state-space models (SSMs) compress history into a fixed-size state that struggles with exact multi-hop retrieval over long prompts.
- **Solution Approaches:**
  - **Mamba-2 + sparse attention hybrids** (`Nemotron Nano 9B v2`: 27 Mamba-2 + 4 attention + 25 MLP layers; `Granite 4.0` H-Micro/H-Tiny: 36 Mamba-2 + 4 attention layers) that keep constant-size recurrent state on most layers while retaining attention for exact recall.
  - **Linear-attention hybrids** (`Qwen3.5-9B`: 24 Gated DeltaNet + 8 attention layers) and **nested/sparse layouts** (`Gemma 3n` MatFormer E2B/E4B; `Gemma 4 26B A4B` MoE) that cut active compute per token.
  - **Lab 01 verification:** Hybrid layouts reduce 128K KV-cache memory by **4.81×** (`Gemma 4 E4B`: `3.53 GB`) to **8.47×** (`Nemotron Nano 9B v2`: `2.01 GB`) versus uniform GQA (`17.00 GB`).
- **Open Gap (What Still Breaks):** Production runtimes and quantized low-bit kernels still lag behind hybrid SSM/linear-attention primitives, forcing vendors to ship parallel dense Transformer variants (`Granite 4.0 Micro`, `Ministral 3 8B`) for broad serving compatibility.
- **Local Sources:** `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/01-gemma4-ministral3-granite42-slm-landscape.md`, `data/exports/lab-verification-results.json`

### 1.4 Long-context KV-cache compression
- **Research Problem:** Modern SLMs ship with 128K–262K native contexts and >128K vocabularies, so at long sequence lengths the KV cache—not the model weights—becomes the primary memory wall that limits concurrent users on a single GPU.
- **Solution Approaches:**
  - **Cross-layer KV-cache sharing** (`Apple Foundation Models` ~3B) and **per-layer embedding caching** (`Gemma 3n`) to keep effective memory footprints down to 2–3 GB on edge devices.
  - **Hybrid NoPE/RoPE sparse attention + storage-aware expert prefetching** (`SmallThinker-4B-A0.6B`) to bound memory traffic during long-context generation.
  - **KV-cache quantization** alongside weights (`W8A8` / `W4A16` regimes audited in `slm-survey-2501-05465.txt` §3.5.1) to expand batch concurrency inside 16–24 GB VRAM envelopes.
- **Open Gap (What Still Breaks):** Aggressive KV-cache quantization below 4 bits or overly aggressive eviction degrades multi-step reasoning chains where early constraints must be recalled verbatim hundreds of tokens later.
- **Local Sources:** `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/01-gemma4-ministral3-granite42-slm-landscape.md`, `raw-material/frontier-sources/03-powerinfer-mlc-llm-edge-runtimes.md`, `data/exports/lab-verification-results.json`

---

## 2. Knowledge Distillation & Synthetic Data Curation

- **Fundamental Limit:** `information`
- **Core Why Question:** Why does structured synthetic teaching data lift a 14B model past its teacher on math and science, yet still fail on factual recall and sub-3B reasoning?

### 2.1 Logit vs trajectory distillation
- **Research Problem:** Raw web text hides the intermediate reasoning steps that connect a problem to its answer, while copying only final outputs discards the teacher's probability distribution and step-by-step error recovery.
- **Solution Approaches:**
  - **Soft-logit distillation** (`Gemma 3`, `Minitron`, `Ministral 3` Cascade Distillation) to transfer full next-token uncertainty distributions from larger models.
  - **Trajectory distillation** from open-weight reasoning teachers (`DeepSeek-R1`, `Qwen3`) that exposes explicit intermediate reasoning steps as dense training supervision.
  - **Small-model-aware blends** (`Mix Distillation`, `On-Policy Self-Distillation`, `REOPOLD`, `SOD`) that adapt trace length and supervision to what sub-3B students can absorb.
- **Open Gap (What Still Breaks):** Distillation scaling laws show distillation beats supervised pretraining only up to a student-size-dependent compute ceiling, and excessively strong teachers can saturate or reverse logit-distillation gains on small students.
- **Local Sources:** `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt`

### 2.2 Phi-4 synthetic textbook & reasoning pipelines
- **Research Problem:** Unstructured web scraping mixes correct reasoning with noise, skipped steps, and stale templates, giving small models weak signal per training token.
- **Solution Approaches:**
  - **Seed-grounded synthetic generation** (`Phi-4`: ~400B synthetic tokens across 50 dataset types) built from curated organic web, code, and scientific seeds rather than ungrounded self-play.
  - **Multi-agent prompting, multi-step rewriting, self-revision, and instruction reversal** so every training example explicitly lays out intermediate logic.
  - **Pivotal Token Search (PTS)** in post-training to isolate the exact decision tokens that flip a solution from wrong to right, enabling `Phi-4` (14B) to surpass teacher GPT-4o on GPQA (`56.1` vs `50.6`) and MATH (`80.4` vs `74.6`) and score `91.8` on fresh Nov 2024 AMC 10/12.
- **Open Gap (What Still Breaks):** Synthetic textbooks teach reasoning structure well but do not replace broad parametric world knowledge: `Phi-4` scores only `3.0` on SimpleQA versus GPT-4o's `39.4` (Phi-4 Table 1) unless paired with external retrieval.
- **Local Sources:** `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`

### 2.3 Plurality & verifier filtering of teacher outputs
- **Research Problem:** Single-pass teacher generations contain silent hallucinations and trivial problems; training a student directly on unfiltered teacher outputs bakes teacher mistakes into the small model.
- **Solution Approaches:**
  - **Plurality/majority filtering** across multiple teacher samples (keeping moderate `3–4/5` agreement and dropping unanimous-trivial or scattered-ambiguous items): verified in Lab 02 to lift synthetic label accuracy from **62.15% to 81.96% (+19.81 pp)** while concentrating **66.46%** of retained tokens on medium-difficulty seeds.
  - **Execution-tested code verification** and unit-test filtering (`Phi-4` coding pipeline) so only runnable, test-passing trajectories enter the training mix.
  - **Rule-based RL refinement** (GRPO on 7,000 math problems for ~\$42 on 4× A40 GPUs; LoRA RL on 1.5B for ~\$9) to sharpen student accuracy after distillation.
- **Open Gap (What Still Breaks):** Majority voting fails when a teacher is confidently and consistently wrong on a misconception, and automated execution verifiers do not exist for open-ended prose, legal judgment, or subjective enterprise tasks.
- **Local Sources:** `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md`, `data/exports/lab-verification-results.json`

### 2.4 Avoiding student mode collapse & teacher bias
- **Research Problem:** Off-policy imitation of a teacher's static traces causes train/inference distribution drift: once a small student makes one early slip at test time, it enters states never seen in the teacher's clean trajectories and spirals into repetitive errors.
- **Solution Approaches:**
  - **Mixing curated organic web/code corpora with diverse synthetic generators** (50 distinct dataset types in `Phi-4`) to prevent stylistic homogenization and mode collapse.
  - **On-policy self-distillation** and small-model learnability adjustments (`slm-survey-2501-05465.txt` §3.1.4–3.1.8) that generate rollouts from the student's own distribution and correct them.
  - **Decontamination and fresh-exam auditing** (`Phi-4` evaluated on uncontaminated Nov 2024 AMC 10/12) to separate genuine reasoning transfer from memorized benchmark patterns.
- **Open Gap (What Still Breaks):** Sub-3B students still exhibit a pronounced learnability gap on long chain-of-thought traces, and inheriting a single teacher's blind spots or refusal habits remains difficult to audit without diverse external evaluation suites.
- **Local Sources:** `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`

---

## 3. Post-Training Quantization & Low-Bit Inference

- **Fundamental Limit:** `information`
- **Core Why Question:** Why does naive 3–4 bit rounding destroy small models even though decode is 79×–1700× memory-bandwidth bound, and how does protecting 1% of channels fix it?

### 3.1 Activation outlier channels
- **Research Problem:** Single-request decoding is memory-bandwidth bound (~1 FLOP/Byte in W16A16; weight traffic is 79× activation traffic in attention and 1700× in FFN, AWQ §2), so shrinking weights to 3–4 bits is essential—but plain round-to-nearest (RTN) collapses perplexity (`OPT-6.7B` INT3-g128 jumps from `10.86` to `23.54`; `OPT-1.3B` jumps from `14.62` to `119.00`, AWQ Table 1).
- **Solution Approaches:**
  - **Identifying the 0.1%–1% salient weight channels by input activation magnitude** rather than weight norm (AWQ §3.1), because large activations amplify tiny weight rounding errors.
  - **Lab 03 verification:** Protecting 1% of channels by weight norm barely moves INT3 MSE (`4.6744 -> 4.6224`), whereas protecting 1% by activation magnitude cuts MSE more than 2× (to `2.0035`).
  - **Group-wise quantization** (group size 128) to localize dynamic-range scaling instead of sharing one scale factor across an entire weight row.
- **Open Gap (What Still Breaks):** Keeping 1% of channels in FP16 mixed precision complicates GPU/NPU kernels and breaks uniform memory coalescing, erasing part of the hardware speed gain.
- **Local Sources:** `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt`, `raw-material/frontier-sources/02-llamacpp-gguf-quantization.md`, `data/exports/lab-verification-results.json`

### 3.2 AWQ per-channel scaling
- **Research Problem:** How to protect activation-salient weight channels without mixed-precision hardware overhead and without overfitting to a small calibration dataset.
- **Solution Approaches:**
  - **Activation-aware per-channel scaling** (`AWQ`: multiply salient weights by `s = s_X^alpha` and fuse `1/s` into the preceding layer) so all weights remain in uniform INT4/INT3 format.
  - **Calibration-light grid search** over `alpha in [0, 1]` without backpropagation or second-order Hessian reconstruction, preserving instruction-tuned and multimodal generalization.
  - **AWQ Table 2 & Lab 03 verification:** Moderate scaling (`s=2` in AWQ, `alpha=0.25` in Lab 03) cuts INT3 MSE **1.61×** (`4.6744 -> 2.9115`) while changing group max `Delta` in only `8.2%` of groups; over-scaling (`s=6`) inflates `Delta` in `67.2%` of groups and degrades MSE to `10.4239`.
- **Open Gap (What Still Breaks):** Per-channel scaling trades off salient-channel error against non-salient-channel error within the same quantization group; at 2–3 bits on small reasoning models, even optimal `alpha` cannot eliminate compounding multi-step error.
- **Local Sources:** `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt`, `raw-material/frontier-sources/04-torchao-llm-compressor-fp4-int4.md`, `data/exports/lab-verification-results.json`

### 3.3 GPTQ, SmoothQuant & rotation-based PTQ
- **Research Problem:** Different deployment targets hit different bottlenecks: weight-only W4A16 accelerates memory-bound small-batch decode, whereas W8A8/W4A4 requires taming activation outliers for compute-bound prefill and large-batch matmuls.
- **Solution Approaches:**
  - **Second-order layer-wise weight reconstruction** (`GPTQ` and `GPTQ-Reorder`, compared directly in AWQ §2 & §5) that compensates rounding error across remaining columns in a block.
  - **Activation-to-weight migration** (`SmoothQuant`, cited in AWQ §3.2) that shifts activation outlier difficulty into weights for W8A8 integer GEMMs.
  - **Hybrid composition (`AWQ + GPTQ` in AWQ Table 9)** and orthogonal rotation families (e.g., SpinQuant-style outlier spreading; noted as an evidence boundary outside the local `.txt` benchmarks).
- **Open Gap (What Still Breaks):** GPTQ's second-order reconstruction can overfit its calibration set and hurt out-of-domain or instruction-following tasks compared to calibration-light AWQ; systematic reasoning audits (`slm-survey-2501-05465.txt` §3.5.1) confirm W8A8 and W4A16 stay near-lossless while sub-4-bit methods sharply degrade small reasoning models.
- **Local Sources:** `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/04-torchao-llm-compressor-fp4-int4.md`

### 3.4 FP4/INT4 hardware kernels & native 4-bit formats
- **Research Problem:** Cutting weight storage by 4× does not automatically yield 4× wall-clock speedup on byte-aligned GPUs because of unpacking overhead, intermediate DRAM writes, and kernel launch latency.
- **Solution Approaches:**
  - **On-the-fly dequantization, platform-aware 4-bit weight packing, and kernel fusion** (`TinyChat` in AWQ §4 achieving **3.2–3.3×** measured speedup over FP16; AWQ kernels integrated in vLLM, TensorRT-LLM, LMDeploy, DirectML, and production quantization stacks such as TorchAO / LLM Compressor).
  - **Native 4-bit floating-point release and training formats:** `MXFP4` (`gpt-oss-20b` fitting 20B total / small-active weights in 16 GB) and `NVFP4` (`Inkling 2 Mini` fitting 26.4B total / 3.4B active in ~20 GB).
  - **Sub-4-bit QAT and ternary recipes** (`BitNet b1.58 2B4T`, `BitNet Distillation`, `ParetoQ`, `EdgeRazor` compressing Qwen3-0.6B from `1.11 GB` to `0.19 GB`) for extreme memory envelopes.
- **Open Gap (What Still Breaks):** Native FP4 hardware acceleration requires modern GPU tensor cores, while TorchAO / LLM Compressor API flags remain external to our local corpus; sub-4-bit QAT still trades away reasoning headroom on hard math/code benchmarks.
- **Local Sources:** `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/02-llamacpp-gguf-quantization.md`, `raw-material/frontier-sources/04-torchao-llm-compressor-fp4-int4.md`

---

## 4. Speculative Drafting with SLMs

- **Fundamental Limit:** `feedback_or_delay`
- **Core Why Question:** Why can a tiny drafter speed up a large model by 3×–6.5× with zero output change, and what breaks multi-step drafting when training data scales or domains shift?

### 4.1 Target-distribution preservation
- **Research Problem:** Standard autoregressive decoding reads every weight of a large target model just to produce one token, creating a serial parameter-read delay on every step, while switching outright to an SLM changes output quality.
- **Solution Approaches:**
  - **Draft-then-verify speculative decoding:** A fast SLM or lightweight draft head proposes `K` candidate tokens, and the target LLM verifies all `K` tokens in one parallel forward pass.
  - **Exact rejection sampling** so every accepted sequence follows the target model's exact probability distribution (mathematically lossless output quality).
  - **Dependent draft heads** sharing the target model's hidden states and vocabulary (`EAGLE` family) instead of hosting a separate standalone draft model.
- **Open Gap (What Still Breaks):** Net speedup collapses to `<=1.0×` whenever draft acceptance falls too low or draft generation latency rivals the target model's single-step latency.
- **Local Sources:** `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`

### 4.2 EAGLE-3 fused multi-layer feature drafting
- **Research Problem:** Earlier feature-prediction drafters (`EAGLE` / `EAGLE-2`) hit an acceptance ceiling even as training data scaled 8×, because forcing a small draft head to predict top-layer target features wastes capacity and starves multi-step drafting of richer representations.
- **Solution Approaches:**
  - **Direct next-token prediction + multi-layer feature fusion** (`l, m, h -> FC -> g`) combining low-, mid-, and high-layer target hidden states so the draft head sees full semantic context.
  - **Training-Time Test (TTT):** Simulating multi-step autoregressive self-feeding during training so the draft head learns to recover from its own imperfect intermediate features instead of only seeing clean target features.
  - **EAGLE-3 & Lab 04 verification:** Naive removal of feature loss stalls accept length at `2.05` (`1.59×` speedup), whereas `EAGLE-3` scales accept length from `3.31` to `4.17` (**3.23×** in Lab 04; up to **6.5×** in the EAGLE-3 paper, ~1.4× over EAGLE-2).
- **Open Gap (What Still Breaks):** Training-time test adds multi-step unrolling cost during drafter training and couples the draft head tightly to one specific target model checkpoint.
- **Local Sources:** `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt`, `data/exports/lab-verification-results.json`

### 4.3 Tree verification at high batch sizes
- **Research Problem:** Linear draft chains waste verification compute when one early token is rejected, while static deep draft trees overload GPU compute at large batch sizes (`B=32–64`) where serving transitions from memory-bound to compute-bound.
- **Solution Approaches:**
  - **Dynamic draft trees** (`EAGLE-2` / `EAGLE-3`) that branch only along high-confidence tokens and verify the entire tree in one masked attention pass.
  - **Batch-aware serving integration** in `SGLang` and `vLLM` (`EAGLE-3` achieving **1.38× / ~40%** throughput gain at batch size 64 in SGLang; Lab 04 reproduces **1.41×** at `B=64`) plus open drafter toolkits like `SpecForge` (up to `4.48×` in SGLang).
  - **Step-level reasoning speculation** (`SpecReason`, `Speculative CoT`, `CoSpec` in `slm-survey-2501-05465.txt` §4.2) that speculates across coarser reasoning steps rather than only exact token matches.
- **Open Gap (What Still Breaks):** At very large compute-bound batch sizes, extra tree-verification FLOPs can erode net throughput gains unless tree width and depth throttle down dynamically with batch load.
- **Local Sources:** `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `data/exports/lab-verification-results.json`

### 4.4 Domain-shift acceptance collapse
- **Research Problem:** A drafter trained on general chat or narrow benchmarks mispredicts specialized vocabulary, code idioms, or high-temperature sampling, causing the target model to reject drafts and making speculation slower than plain decoding.
- **Solution Approaches:**
  - **Scaling drafter training data across diverse domains** (enabled by EAGLE-3's data-scaling law) to widen in-domain coverage.
  - **Heterogeneous-vocabulary drafting and domain-adapted draft heads** (`slm-survey-2501-05465.txt` §4.2) tailored to enterprise code, JSON, or reasoning traces.
  - **Runtime acceptance-rate telemetry** that automatically shortens draft depth or bypasses speculation when rolling acceptance drops below breakeven (Lab 04 shows severe domain shift drops speedup to **0.91×**—slower than no speculation).
- **Open Gap (What Still Breaks):** High sampling temperatures, unseen domain jargon, and frequent target-model updates still require either online drafter adaptation or automatic fallback to avoid latency regressions.
- **Local Sources:** `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `data/exports/lab-verification-results.json`

---

## 5. SLMs for Agentic AI & Tool Use

- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Core Why Question:** Why do production agents spend 60–80% of their budget calling generalist frontier LLMs for narrow repetitive tool calls, and when does converting those calls to SLMs pay off?

### 5.1 NVIDIA `2506.02153` routine-invocation thesis
- **Research Problem:** Agentic workflows decompose tasks into many repetitive, schema-bound code-to-model calls, yet teams default to a single generalist 70B–175B+ LLM endpoint shaped by ~\$57B in centralized cloud LLM capex.
- **Solution Approaches:**
  - **NVIDIA's V1–V3 thesis** (`arXiv:2506.02153`): SLMs are (V1) sufficiently powerful for most agentic subtasks, (V2) operationally better suited for modular, local, controllable execution, and (V3) necessarily more economical (**10–30×** lower latency, energy, and FLOPs for a 7B SLM vs 70B–175B LLM).
  - **Heterogeneous agent design** where specialized SLMs handle routine invocations by default and escalate only open-ended planning or hard synthesis to a frontier LLM.
  - **Case-study replacement estimates** (`nvidia-slm-agentic-ai-2506-02153.txt` Appendix B): ~**40%** of LLM calls in Open Operator, ~**60%** in MetaGPT, and ~**70%** in Cradle can be reliably handled by specialized SLMs.
- **Open Gap (What Still Breaks):** Open-ended, long-horizon multi-step planning and ambiguous recovery from unexpected tool failures remain the weakest regimes for standalone SLMs.
- **Local Sources:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`, `raw-material/auto-ingested/https-arxiv-org-abs-2506-02153.txt`, `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md`

### 5.2 Trace-driven LLM-to-SLM conversion pipelines
- **Research Problem:** Migrating a working LLM-backed agent to SLMs from scratch is risky because teams lack labeled subtask datasets and do not know which prompts can safely move off the frontier model.
- **Solution Approaches:**
  - **NVIDIA's 6-step LLM-to-SLM conversion algorithm** (`arXiv:2506.02153` §5): log production LLM calls, scrub/curate traces, cluster recurring subtasks, select candidate SLMs, fine-tune specialists via LoRA/DoRA, and iterate with live evaluation.
  - **Shadow evaluation and incremental traffic cutover** with automatic fallback to the frontier LLM whenever schema or verifier checks fail.
  - **Lab 05 verification:** Heterogeneous conversion cuts episode cost by **36.0%** on Open Operator (`1.52×` speedup), **54.0%** on MetaGPT (`2.04×` speedup), and **63.0%** on Cradle (`2.47×` speedup) even with a 5% fallback escalation rate.
- **Open Gap (What Still Breaks):** Trace pipelines depend on clean logging, PII scrubbing, and reliable success signals; noisy or unlabeled production logs can distill broken agent habits into the specialist SLM.
- **Local Sources:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`, `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md`, `data/exports/lab-verification-results.json`

### 5.3 Structured JSON & function-calling specialization
- **Research Problem:** Downstream agent harnesses parse strict JSON and API schemas where a single stray key, wrong type, or hallucinated argument breaks execution—yet generalist LLMs can still drift in format without heavy prompting.
- **Solution Approaches:**
  - **Task-specialized tool-calling SLMs** (`xLAM-2-8B`, `Tool-N1-7B/14B`, `Agent Distillation` 0.5B–3B, `Nemotron-H`, `Hymba-1.5B`, `Phi-3/4`) trained directly on function-calling schemas.
  - **Prompt compression for tool definitions** (`EffGen` compressing tool prompts by **57%** in `slm-survey-2501-05465.txt` §4.3) to cut prefill overhead on repeated multi-turn tool loops.
  - **Overnight LoRA/DoRA fine-tuning** (a few GPU-hours) to lock a specialist SLM onto exact enterprise JSON schemas and regional compliance rules.
- **Open Gap (What Still Breaks):** When upstream API schemas change frequently or agents must compose dozens of previously unseen tools zero-shot, narrowly fine-tuned SLMs lose flexibility unless retrained or backed by a generalist fallback.
- **Local Sources:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`

### 5.4 Fine-tuning breakeven & drift monitoring
- **Research Problem:** Fine-tuning and hosting a specialist SLM incurs upfront training and engineering overhead; if a workflow has low episode volume or its tool schemas drift quickly, specialization never pays back its cost.
- **Solution Approaches:**
  - **Explicit breakeven accounting** (Lab 05: with \$24 LoRA fine-tuning cost, specialization breaks even in **450 episodes** on Open Operator, **300 episodes** on MetaGPT, and **257 episodes** on Cradle).
  - **Micro-budget RL/LoRA specialization** (\$9 LoRA RL on 1.5B; \$42 GRPO on 7,000 math problems in `slm-survey-2501-05465.txt` §3.2) that lowers upfront adaptation cost so moderate-volume workflows pay back rapidly.
  - **Continuous drift monitoring** on schema-parse failures, tool-error rates, and escalation rates to trigger retraining before silent quality decay accumulates.
- **Open Gap (What Still Breaks):** Enterprises often undercount ongoing MLOps overhead—versioning multiple LoRA adapters, monitoring distribution drift, and maintaining fallback routing—which can narrow net savings on low-volume workflows.
- **Local Sources:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md`, `data/exports/lab-verification-results.json`

---

## 6. Heterogeneous Routing & Model Cascades

- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Core Why Question:** Why can a lightweight router cut inference spend by 2×–4× without losing quality in-domain, yet perform worse than random coin-flipping under domain shift?

### 6.1 Pre-generation routing via RouteLLM
- **Research Problem:** API prices span >50× between small and frontier models (e.g., Claude-3 Haiku \$1.25 vs Opus \$75 per 1M output tokens, RouteLLM §1), yet sending every query to the strong model wastes budget while statically using the weak model breaks hard queries.
- **Solution Approaches:**
  - **Preference-trained win-probability routers (`RouteLLM`, ICLR 2025):** Estimate `P_theta(win_strong | q)` from Chatbot Arena human preferences and dispatch to `M_weak` if `P < alpha` else `M_strong`, invoking only a single model per query.
  - **Lightweight router architectures** (matrix factorization, similarity-weighted ranking, BERT/causal-LLM classifiers) that add negligible pre-generation latency and generalize to unseen strong/weak pairs.
  - **Domain- and step-level routers** (`Arch-Router` 1.5B; `AgentRouter` cutting cost **72%** at **97.3%** frontier quality; `Switchcraft` cutting cost **59%** while raising accuracy).
- **Open Gap (What Still Breaks):** Pre-generation routers must judge query difficulty from the prompt alone before seeing any model output, making subtle traps or deceptive short prompts hard to classify reliably.
- **Local Sources:** `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/05-slm-llm-routing-and-cascades.md`

### 6.2 Confidence-based cascading & verification
- **Research Problem:** When prompt text alone cannot reveal whether an SLM will succeed, pre-generation routing either over-escalates (wasting money) or under-escalates (leaking bad answers).
- **Solution Approaches:**
  - **Sequential cascades** (`Frugal-GPT`, `AutoMix`, cited in RouteLLM §1–2) that run the cheap SLM first and escalate to the frontier LLM only when an answer verifier or confidence score flags uncertainty.
  - **Confidence-aware rejection SLMs** (`SATER` in `slm-survey-2501-05465.txt` §4.3) and **calibrated System-1 decision models** (`AnyS1` compiling >1,000 skills into a 4B model with fallback, cutting episode cost **75–91%** and call time **63–92%**).
  - **Escalating LLM judges** (`JEV-as-a-Judge` in `slm-survey-2501-05465.txt` §4.4) that defer uncertain pairs to a frontier judge, matching or beating the frontier judge at **41%** of its fee.
- **Open Gap (What Still Breaks):** Cascades pay double latency on escalated queries (weak generation + verifier + strong generation), and small System-1 judges exhibit position-swap and CALM biases on 3–8 of 12 tests even when calibration curves look clean.
- **Local Sources:** `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/05-slm-llm-routing-and-cascades.md`

### 6.3 Cost-Performance Threshold calibration
- **Research Problem:** Comparing routers by a single accuracy number hides how smoothly they trade cost against quality across different SLA budgets and shifting query mixes.
- **Solution Approaches:**
  - **Standardized RouteLLM metrics:** Performance Gap Recovered (`PGR`), Average Performance Gap Recovered (`APGR`), and Call-Performance Threshold (`CPT(x%)`, the minimum percentage of strong-model calls needed to recover `x%` of the strong/weak gap).
  - **Tunable threshold `alpha in [0, 1]`** calibrated on held-out traffic so operators can dial cost vs quality live without retraining the router.
  - **Lab 06 verification:** An in-domain calibrated router achieves **APGR `0.7692`** (+53.85% over random `0.50`), hitting `CPT50` at just **22.5%** strong calls (**4.30×** cost saving) and `CPT80` at **46.1%** strong calls (**2.14×** saving).
- **Open Gap (What Still Breaks):** Threshold calibration drifts as soon as either the upstream user query mix shifts or a provider silently updates the underlying weak/strong model weights.
- **Local Sources:** `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt`, `data/exports/lab-verification-results.json`

### 6.4 Out-of-distribution misrouting & preference-data augmentation
- **Research Problem:** Routers trained on general chat preferences (e.g., Chatbot Arena) misclassify specialized math, code, or agent-harness prompts—sometimes performing worse than random routing and silently sending hard queries to weak models.
- **Solution Approaches:**
  - **Preference-data augmentation** (RouteLLM §3–4: adding golden-labeled or LLM-judged domain pairs to Arena data) to anchor the router's difficulty boundary on target workloads.
  - **Lab 06 verification:** Under OOD shift without augmentation, APGR collapses below random to **`0.4791`** (`CPT50` jumps from `22.5%` to `59.6%` strong calls); domain preference augmentation recovers APGR to **`0.6952`** (`CPT50` back to `30.0%`, `3.26×` saving).
  - **Canary auditing** on fresh traffic slices to catch zero-shot router collapse (`slm-survey-2501-05465.txt` §4.4 notes zero-shot System-1 routers failed to beat chance on novel agent-harness decision points).
- **Open Gap (What Still Breaks):** Zero-shot routing on novel closed-loop agent environments (`System1-Arena`) still struggles, requiring continuous domain-labeled preference feedback rather than set-and-forget router weights.
- **Local Sources:** `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/05-slm-llm-routing-and-cascades.md`, `data/exports/lab-verification-results.json`

---

## 7. On-Device & Edge SLM Serving

- **Fundamental Limit:** `boundary_constraint`
- **Core Why Question:** Why do 8–16 GB phones, laptops, and edge boards hit hard RAM and thermal walls that cut sustained speed in half even when peak benchmarks look fast?

### 7.1 Consumer RAM/VRAM ceilings & KV caps
- **Research Problem:** Edge devices share tight 8–24 GB RAM/VRAM budgets with the OS and apps, so a model that barely fits its weights leaves zero headroom for KV cache and crashes at modest context lengths.
- **Solution Approaches:**
  - **Co-designing footprint for target memory tiers** (`Gemma 3n` E2B/E4B at 2–3 GB; `gpt-oss-20b` MXFP4 in 16 GB; `Inkling 2 Mini` NVFP4 in ~20 GB).
  - **Pairing 4-bit weights with hybrid attention/SSM layouts** so 128K+ context stays inside edge RAM instead of saturating memory at 4K tokens.
  - **Lab 07 verification:** An 8 GB smartphone cannot fit a 7B dense INT4 model at 4K context (`3.85 GB` weights + OS + KV exceeds budget), whereas a 3B hybrid INT4 model (`1.65 GB` weights) fits comfortably; a 16 GB laptop fits a 20B-A3B INT4 MoE (`11.0 GB` weights, `6K` max ctx, `43.0 tok/s`).
- **Open Gap (What Still Breaks):** Even when weights fit in 16 GB unified memory (like 20B-A3B INT4 MoE), remaining KV-cache headroom can cap usable context around ~6K tokens unless hybrid or quantized KV layouts are used.
- **Local Sources:** `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/03-powerinfer-mlc-llm-edge-runtimes.md`, `data/exports/lab-verification-results.json`

### 7.2 `llama.cpp` & GGUF block quantization
- **Research Problem:** Consumer CPUs and heterogeneous laptops lack uniform data-center tensor-core formats, so distributing and running quantized SLMs offline requires portable, low-overhead block formats.
- **Solution Approaches:**
  - **Group-wise low-bit weight quantization** (group size 128 in `llama.cpp`, `exllama`, `FlexGen`, cited in AWQ §2) that shrinks weight DRAM traffic by ~4× for memory-bandwidth-bound local decode.
  - **Portable single-file packaging** (GGUF ecosystem in `llama.cpp`) enabling zero-cloud offline execution across x86/ARM CPUs, Apple Silicon, and consumer GPUs.
  - **Activation-aware scaling before block quantization** (AWQ / group-wise INT4) to prevent perplexity collapse on smaller 1B–7B models.
- **Open Gap (What Still Breaks):** Specific GGUF binary header specifications are external to our local `.txt` corpus; empirically, pushing block quantization below 4 bits (INT3/INT2) sharply increases reasoning failure rates on smaller SLMs (`slm-survey-2501-05465.txt` §3.5.1).
- **Local Sources:** `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/02-llamacpp-gguf-quantization.md`

### 7.3 Sparse & hybrid CPU-GPU execution (MLC-LLM, TinyChat, Flash-MoE)
- **Research Problem:** Edge SoCs combine heterogeneous CPUs, mobile GPUs, NPUs, and flash storage, yet naive offloading incurs up to 10× framework overhead and wastes energy moving tensors across buses.
- **Solution Approaches:**
  - **Compiled cross-hardware runtimes:** `TinyChat` (on-the-fly dequantization + kernel fusion reaching **3.2–3.3×** over FP16; `30 tok/s` for 13B on 8 GB RTX 4070; 8 GB / 15 W Jetson Orin Nano) and `MLC-LLM` (TVM compilation across edge CPUs/GPUs, AWQ §2 & §4).
  - **Storage-aware sparse MoE prefetching** (`SmallThinker-4B-A0.6B` prefetching experts from storage during attention; `Apple Foundation Models` 2026 loading sparse 20B experts from flash on demand) and hardware-in-the-loop architecture search (`MobileLLM-Flash`).
  - **Sparse-neuron CPU/GPU split runtimes** (`PowerInfer` category, noted as external to local `.txt` benchmarks in Frontier Source 03) alongside stage-aware CPU-prefill / GPU-or-NPU-decode scheduling.
- **Open Gap (What Still Breaks):** Stage-level mobile profiling (`slm-survey-2501-05465.txt` §4.5) shows CPUs beat NPUs by up to **1.6×** in prefill, NPUs give only **1.05–1.2×** in decode, heavier NPU offloading can raise energy by up to **51%**, and framework implementation gaps reach **10×** on NPUs.
- **Local Sources:** `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt`, `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/03-powerinfer-mlc-llm-edge-runtimes.md`

### 7.4 Mobile thermal throttling & sustained vs peak tok/s
- **Research Problem:** Short cold-start benchmarks report peak tokens/second that vanish within seconds on fanless smartphones and thin laptops once sustained memory bandwidth and compute heat up the SoC.
- **Solution Approaches:**
  - **Reporting both peak and thermally throttled sustained throughput** (`slm-survey-2501-05465.txt` §4.5 documents iPhone 16 Pro losing nearly half its throughput within two iterations on 4-bit Qwen2.5-1.5B).
  - **Lab 07 verification:** An 8 GB phone throttles a 3B hybrid INT4 model from **28.9 peak tok/s** down to **15.0 sustained tok/s** (nearly 50% drop), whereas an actively cooled 24 GB consumer GPU sustains **163.5 tok/s** on 7B INT4 (vs `166.8` peak).
  - **Budgeting edge UX** around sustained tok/s, short bursty agent turns, and energy-per-token rather than peak FLOPs.
- **Open Gap (What Still Breaks):** Long chain-of-thought reasoning on smartphones triggers severe thermal throttling and battery drain, making multi-minute local reasoning impractical without cloud escalation or aggressive thinking-budget caps.
- **Local Sources:** `raw-material/auto-ingested/slm-survey-2501-05465.txt`, `raw-material/frontier-sources/03-powerinfer-mlc-llm-edge-runtimes.md`, `data/exports/lab-verification-results.json`

---

## 8. Production SLM Unit Economics & SLOs

- **Fundamental Limit:** `waiting_or_movement`
- **Core Why Question:** Why is a single-GPU 8B SLM 32× cheaper per million tokens than a 4-GPU 70B LLM at high traffic, yet more expensive than a pay-per-token API when traffic is sparse?

### 8.1 Single-GPU SLM vs multi-GPU LLM throughput
- **Research Problem:** Serving a 70B+ LLM requires sharding weights across 4–8 GPUs with tensor-parallel all-reduce synchronization on every layer, multiplying hourly GPU rent and adding inter-GPU communication latency.
- **Solution Approaches:**
  - **Fitting 3B–14B SLMs (or 20B–26B FP4 MoE SLMs) cleanly onto a single GPU** with zero tensor-parallel all-reduce overhead (`nvidia-slm-agentic-ai-2506-02153.txt` §3.2: 10–30× lower latency, energy, and FLOPs for 7B vs 70B–175B).
  - **Data-parallel horizontal scaling** of independent single-GPU SLM replicas, which isolates failures and scales linearly with traffic without cross-GPU NVLink stalls.
  - **Lab 08 verification:** A 1×GPU 8B FP8 SLM sustains **40.0 QPS** under P99 SLOs (`TTFT <= 500 ms`, `TPOT <= 40 ms`), compared to only **5.0 QPS** for a 4×GPU TP4 70B FP8 LLM—an **8×** throughput lead on 1/4 the GPUs.
- **Open Gap (What Still Breaks):** Single-GPU SLM throughput still saturates sharply once active batch size pushes past the compute knee and queueing delay spikes (Lab 08: 8B SLM breaches P99 TTFT at `50 QPS`).
- **Local Sources:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`, `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md`, `data/exports/lab-verification-results.json`

### 8.2 $/M-token unit economics & utilization breakeven QPS
- **Research Problem:** Teams often quote best-case saturated GPU $/M-token numbers, ignoring that a dedicated GPU costs the same hourly rent whether it serves 40 QPS or sits 99% idle overnight.
- **Solution Approaches:**
  - **Computing realized $/M tokens** as hourly GPU cost divided by actual served tokens/hour across the full QPS load curve rather than peak capacity.
  - **Lab 08 verification:** At saturated SLO load (`40 QPS`), 1×GPU 8B SLM (\$2/hr) reaches **\$0.0181/M** tokens vs 4×GPU 70B LLM's **\$0.5787/M** at `5 QPS` (**31.97×** saturated advantage), but at `0.2 QPS` the same 8B GPU costs **\$3.6169/M**.
  - **Calculating exact utilization breakeven QPS** before provisioning dedicated GPUs (Lab 08: **0.723 QPS** breakeven for a \$2/hr GPU vs a \$1.00/M serverless API at 768 tokens/query).
- **Open Gap (What Still Breaks):** Diurnal traffic troughs, multi-region redundancy, and cold-start autoscaling lag force production fleets to carry spare headroom that raises real-world $/M tokens above steady-state lab curves.
- **Local Sources:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`, `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md`, `data/exports/lab-verification-results.json`

### 8.3 P99 TTFT & TPOT SLO enforcement
- **Research Problem:** Maximizing raw tokens/second by packing huge batches ruins interactive user experience because prefill queueing blows up P99 time-to-first-token (TTFT) and batch compute saturation slows time-per-output-token (TPOT).
- **Solution Approaches:**
  - **Enforcing explicit dual tail-latency budgets** (Lab 08: `P99 TTFT <= 500 ms` and `P99 TPOT <= 40 ms`) as hard admission-control boundaries when sizing GPU capacity.
  - **Combining continuous batching, AWQ/FP8 weight compression, and hybrid KV-cache layouts** so more concurrent requests stay below the queueing knee.
  - **Lab 08 verification:** 1×GPU 8B SLM stays at `68.2 ms` P99 TTFT and `6.46 ms` P99 TPOT at `40 QPS` (`37.8%` utilization), then hits a queueing cliff at `50 QPS`; 4×GPU 70B hits its queueing cliff immediately past `5 QPS` (`151.7 ms -> >9999 ms` at `10 QPS`).
- **Open Gap (What Still Breaks):** Highly variable prompt lengths (e.g., sudden 64K–128K RAG prompts mixed with 512-token tool calls) cause head-of-line prefill blocking that breaks P99 TTFT unless prefill and decode are chunked or disaggregated.
- **Local Sources:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`, `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md`, `data/exports/lab-verification-results.json`

### 8.4 Self-hosted GPU fleet vs pay-per-token API crossover
- **Research Problem:** Organizations either over-spend on frontier pay-per-token APIs at high steady volume or over-provision idle self-hosted GPU clusters for bursty, low-volume internal agents.
- **Solution Approaches:**
  - **Hybrid serving topology:** Run a dedicated single-GPU SLM fleet for high-volume baseline traffic above utilization breakeven (`>0.723 QPS` in Lab 08) and burst overflow or hard routed queries to pay-per-token frontier APIs.
  - **Combining RouteLLM-style routing (Lab 06) with dedicated SLM serving (Lab 08)** so 70–80% of routine volume runs at ~\$0.02–\$0.07/M tokens while rare hard queries use frontier APIs without provisioning idle 4×GPU 70B clusters.
  - **Using agent operational logs** to verify volume stability and routine share (40–70% in `nvidia-slm-agentic-ai-2506-02153.txt` Appendix B) before committing to reserved GPU capacity.
- **Open Gap (What Still Breaks):** Dedicated hosting carries hidden engineering, on-call, and compliance overhead that pay-per-token APIs absorb; below steady breakeven traffic, serverless APIs remain cheaper even when per-token list prices look 10×–50× higher.
- **Local Sources:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`, `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt`, `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md`, `data/exports/lab-verification-results.json`

---

## Verified Local Evidence Index & Boundaries

- **7 Primary arXiv Sources (`raw-material/auto-ingested/`):** `slm-survey-2501-05465.txt` (`sha256:96300574940a...`), `phi4-technical-report-2412-08905.txt` (`sha256:acf6eae02a56...`), `awq-activation-aware-quantization-2306-00978.txt` (`sha256:1caf3363986e...`), `eagle3-speculative-decoding-2503-01840.txt` (`sha256:a60df2c2155c...`), `nvidia-slm-agentic-ai-2506-02153.txt` (`sha256:b402a1964717...`), `https-arxiv-org-abs-2506-02153.txt` (`sha256:8c1d3df01478...`), `routellm-cascade-routing-2406-18665.txt` (`sha256:fb43c19b4091...`).
- **6 Frontier Sources (`raw-material/frontier-sources/`):** `01-gemma4-ministral3-granite42-slm-landscape.md`, `02-llamacpp-gguf-quantization.md`, `03-powerinfer-mlc-llm-edge-runtimes.md`, `04-torchao-llm-compressor-fp4-int4.md`, `05-slm-llm-routing-and-cascades.md`, `06-enterprise-slm-unit-economics.md`.
- **8 Zero-GPU Verification Labs:** `data/exports/lab-verification-results.json` (`lab01` through `lab08`).
- **Evidence Boundary:** Specific external tooling APIs or binary specs (`SpinQuant` rotation matrices, `TorchAO` / `LLM Compressor` CLI flags, `PowerInfer` sparse-neuron benchmarks, `GGUF` binary headers) are referenced only at the category level where noted in the frontier sources; all quantitative claims above are strictly pinned to the verified local files and Zero-GPU labs.
