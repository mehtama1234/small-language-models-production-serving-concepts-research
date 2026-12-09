# Themes & 3-Lens Frontier Survey: Small Language Models & Production Serving

- **Repository:** `small-language-models-production-serving-concepts-research`
- **Review Status:** `draft_awaiting_meaning_review`
- **Claims Allowed:** `false`
- **Inspection Scope:** `selected_sections_read` across all 7 verified local sources in `raw-material/auto-ingested/` and 6 frontier syntheses in `raw-material/frontier-sources/`.

---

## Executive 8-Pillar Map

| # | Wave | Theme Slug | Fundamental Limit | Primary Local Anchor |
|---|---|---|---|---|
| 01 | Wave 1 | `01-slm-architecture-and-data-efficiency` | `sample_support` | `raw-material/auto-ingested/slm-survey-2501-05465.txt` |
| 02 | Wave 1 | `02-knowledge-distillation-and-synthetic-data` | `information` | `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt` |
| 03 | Wave 1 | `03-post-training-quantization-awq-fp4` | `information` | `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` |
| 04 | Wave 1 | `04-speculative-drafting-with-slms-eagle3` | `feedback_or_delay` | `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt` |
| 05 | Wave 2 | `05-slm-agentic-workflows-and-tool-calling` | `boundary_constraint` | `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` |
| 06 | Wave 2 | `06-slm-llm-routing-and-cascades` | `incentive_or_proxy_gap` | `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt` |
| 07 | Wave 2 | `07-on-device-edge-serving-and-thermal-limits` | `waiting_or_movement` | `raw-material/auto-ingested/slm-survey-2501-05465.txt` (§4.5) & `awq-activation-aware-quantization-2306-00978.txt` (§4) |
| 08 | Wave 2 | `08-enterprise-slm-unit-economics-and-migration` | `incentive_or_proxy_gap` | `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (§1, §3.2, §6) |

---

## Wave 1 Pillars (01–04)

### 01. SLM Architecture & Data Efficiency (`01-slm-architecture-and-data-efficiency`)
- **Fundamental Limit:** `sample_support`
- **Primary Local Anchor:** `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792…`, Table 1–2, Figure 3, §2.1, §3.4.3) and `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (§3.1).
- **Academia Signal:** Over-training beyond compute-optimal token ratios, curated pretraining mixtures (`Nemotron-CLIMB`, `MobileLLM-R1` using 2T curated tokens / 11.7% of Qwen3's token budget), and interleaved layer designs (local/global attention, Gated DeltaNet, Mamba-2, NoPE) demonstrate that capability per active parameter is bounded more by training-sample support and KV-cache structure than raw dense parameter count.
- **Industrial Lab Signal:** 15 of 28 SLM releases from mid-2025 onward use hybrid SSM/linear-attention or small-active MoE layouts (`Gemma 4 E4B` 35 local + 7 global layers, `Qwen3.5-9B` 24 Gated DeltaNet + 8 attention, `Nemotron Nano 9B v2` 27 Mamba-2 + 4 attention + 25 MLP, `Granite 4.0` 36 Mamba-2 + 4 attention, `gpt-oss-20b` 32 experts top-4), alongside 128K–262K native contexts and >128K vocabularies.
- **Industry Production Signal:** Teams still maintain dense transformer variants (`Granite 4.0 Micro`, `Ministral 3 8B`) because production runtimes and quantized kernels lag behind hybrid SSM/linear-attention primitives, and long-context KV-cache memory dominates single-GPU capacity (16–24 GB).
- **Gap Diagnosis:** Effective-size benchmarks often compare heavily overtrained or test-time-scaled SLMs against older LLMs without holding token budget or inference FLOPs constant; hybrid architectures win on long-context throughput but face uneven kernel/compiler support in production serving stacks.

### 02. Knowledge Distillation & Synthetic Data (`02-knowledge-distillation-and-synthetic-data`)
- **Fundamental Limit:** `information`
- **Primary Local Anchor:** `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt` (SHA-256: `acf6eae02a56f9ce…`, §1–2, Table 1) and `raw-material/auto-ingested/slm-survey-2501-05465.txt` (§3.1.4–3.1.8, §3.4.1, Figure 6).
- **Academia Signal:** Distillation scaling laws show distillation beats supervised pretraining only up to a student-size-dependent compute ceiling; excessively strong teachers can saturate or reverse logit-distillation gains; and sub-3B students exhibit a small-model learnability gap on long CoT traces (`Mix Distillation`, `On-Policy Self-Distillation`, `REOPOLD`, `SOD`).
- **Industrial Lab Signal:** `Phi-4` (14B) builds ~400B synthetic tokens across 50 dataset types via curated organic seeds, plurality-filtered questions, multi-step rewriting, self-revision, instruction reversal, and execution-tested code—surpassing its teacher GPT-4o on GPQA (56.1 vs 50.6) and MATH (80.4 vs 74.6) and scoring 91.8 on fresh Nov 2024 AMC 10/12. Open-weight reasoning teachers (`DeepSeek-R1`, `Qwen3`) and prune-then-distill pipelines (`Minitron`, `Ministral 3` Cascade Distillation) now dominate student creation.
- **Industry Production Signal:** Enterprises adopt synthetic data + distillation to compress domain workflows into 3B–14B models, but pure synthetic corpora still leave severe factual-recall gaps (e.g., `Phi-4` scores 3.0 on SimpleQA vs GPT-4o's 39.4, Table 1).
- **Gap Diagnosis:** Synthetic reasoning traces carry dense step-by-step teaching information that organic web text hides, yet off-policy imitation causes train/inference distribution drift and factual memorization still scales with parameter capacity unless paired with retrieval.

### 03. Post-Training Quantization: AWQ, INT4 & FP4 (`03-post-training-quantization-awq-fp4`)
- **Fundamental Limit:** `information`
- **Primary Local Anchor:** `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` (SHA-256: `1caf3363986e0594…`, §1–4, Tables 1–3, Figure 2–3) and `raw-material/auto-ingested/slm-survey-2501-05465.txt` (§3.5.1, §4.5).
- **Academia Signal:** Weight-only low-bit compression works because LLM decode is memory-bandwidth bound (arithmetic intensity ~1 FLOP/Byte in W16A16 vs 4 in W4A16; weight traffic is 79×–1700× activation traffic). `AWQ` proves that only 0.1%–1% of weight channels—identified by **activation magnitude**, not weight norm—carry disproportionate output error, and per-channel scaling (`s = s_X^alpha`) cuts salient error by `(Delta'/Delta)*(1/s)` without mixed-precision hardware overhead or calibration overfitting.
- **Industrial Lab Signal:** Native 4-bit floating-point formats (`MXFP4` in `gpt-oss-20b` fitting 20B in 16 GB; `NVFP4` in `Inkling 2 Mini` fitting 26.4B in ~20 GB) and sub-4-bit QAT (`BitNet b1.58`, `ParetoQ`, `EdgeRazor`) push compression from post-training into pretraining and release formats.
- **Industry Production Signal:** `AWQ` is integrated across vLLM, TensorRT-LLM, HuggingFace, LMDeploy, and DirectML; `TinyChat` translates 4-bit storage into 3.2–3.3× measured speedup on desktop/mobile GPUs via on-the-fly dequantization and kernel fusion.
- **Gap Diagnosis:** Systematic reasoning-model audits (`slm-survey-2501-05465.txt` §3.5.1) show W8A8 and W4A16 remain near-lossless, whereas sub-4-bit quantization causes sharp accuracy degradation on smaller models and harder multi-step reasoning tasks—precisely where error compounds across long chains.

### 04. Speculative Drafting with SLMs & EAGLE-3 (`04-speculative-drafting-with-slms-eagle3`)
- **Fundamental Limit:** `feedback_or_delay`
- **Primary Local Anchor:** `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt` (SHA-256: `a60df2c2155c0220…`, §1–3, Figures 1–5) and `raw-material/auto-ingested/slm-survey-2501-05465.txt` (§4.2).
- **Academia Signal:** Autoregressive decoding incurs a full parameter-read delay per token. `EAGLE-3` diagnoses why feature-prediction drafters (`EAGLE` / `EAGLE-2`) plateau when training data scales: constraining the draft head to predict top-layer target features limits expressiveness and starves multi-step prediction of intermediate representations. Replacing feature loss with direct token prediction, multi-layer feature fusion (`l, m, h -> FC -> g`), and **training-time test** unlocks a data-scaling law for draft acceptance.
- **Industrial Lab Signal:** `EAGLE-3` reaches up to **6.5×** speedup (~1.4× over `EAGLE-2` at batch size 1) and improves throughput by **1.38× (40%) at batch size 64** in `SGLang`. `SpecForge` provides open drafters up to 4.48× in SGLang, while heterogeneous-vocabulary drafting and step-level reasoning speculation (`SpecReason`, `Speculative CoT`, `CoSpec`) extend drafting beyond single-token exact-match trees.
- **Industry Production Signal:** Production serving engines (`SGLang`, `vLLM`) deploy dependent lightweight drafters (`EAGLE-3`) alongside dynamic draft trees to cut tail latency on reasoning models whose long chains of thought dominate serving cost.
- **Gap Diagnosis:** Acceptance length still degrades under domain shift, high temperature, or poorly matched draft-target vocabularies; at very large compute-bound batch sizes, draft-tree verification overhead can erode net throughput gains unless tree depth adapts dynamically.

---

## Wave 2 Pillars (05–08)

### 05. SLM Agentic Workflows & Tool Calling (`05-slm-agentic-workflows-and-tool-calling`)
- **Fundamental Limit:** `boundary_constraint`
- **Primary Local Anchor:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (SHA-256: `b402a1964717b246…`, §2–3) and `raw-material/auto-ingested/slm-survey-2501-05465.txt` (§4.3).
- **Academia Signal:** Agentic systems expose narrow, repetitive, schema-bound model-to-tool interfaces (`code <-> model`); specialized SLMs (`xLAM-2-8B`, `Tool-N1-7B/14B`, `Agent Distillation` 0.5B–3B, `EffGen` compressing tool prompts by 57%) match or beat generalist LLMs on constrained tool calling.
- **Industrial Lab Signal:** NVIDIA's position paper formalizes views V1–V3 (sufficiently powerful, operationally suitable, necessarily economical) and highlights fine-tuned SLMs (`Nemotron-H`, `Hymba-1.5B`, `Phi-3/4`) achieving strict behavioral and formatting alignment.
- **Industry Production Signal:** Production agents rely on strict JSON/API schema compliance where a single formatting hallucination breaks downstream code; SLMs can be fine-tuned overnight via LoRA to lock onto exact tool schemas.
- **Gap Diagnosis:** Evidence concentrates on well-defined tool-calling and instruction-following benchmarks; open-ended, long-horizon multi-step planning remains the weakest regime for standalone SLMs.

### 06. SLM + LLM Routing & Cascades (`06-slm-llm-routing-and-cascades`)
- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Primary Local Anchor:** `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt` (SHA-256: `fb43c19b4091b3e3…`, §1–3) and `raw-material/auto-ingested/slm-survey-2501-05465.txt` (§4.3–4.4).
- **Academia Signal:** `RouteLLM` learns a preference-based win-probability predictor `P_theta(win_strong | q)` with a tunable cost threshold `alpha` to invoke a single model per query, cutting costs by >2× without quality loss while avoiding cascade latency penalties (`Frugal-GPT`, `AutoMix`).
- **Industrial Lab Signal:** Step-level routers (`AgentRouter`: 72% cost reduction at 97.3% frontier quality; `Switchcraft`: 59% lower cost at higher accuracy) and System-1 decision models (`AnyS1`: 75–91% episode cost reduction; `JEV-as-a-Judge`: 41% fee) push routing inside multi-step agent loops.
- **Industry Production Signal:** Heterogeneous SLM-default / LLM-fallback pipelines reconcile the 50×+ API price spread (e.g., Haiku \$1.25 vs Opus \$75 per 1M output tokens) with SLA quality guarantees.
- **Gap Diagnosis:** Zero-shot routers can fail to beat chance on novel agent-harness decision points, and System-1 judges exhibit position-swap and CALM biases on 3–8 of 12 tests—meaning uncalibrated proxy routers silently leak hard queries to weak models.

### 07. On-Device Edge Serving & Thermal Limits (`07-on-device-edge-serving-and-thermal-limits`)
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Local Anchor:** `raw-material/auto-ingested/slm-survey-2501-05465.txt` (§4.5, §3.3.2) and `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` (§1, §4).
- **Academia Signal:** Stage-level mobile profiling reveals that thermal throttling (iPhone 16 Pro losing ~50% throughput within two iterations), prefill/decode CPU-vs-NPU asymmetry (CPUs up to 1.6× faster in prefill; NPU offloading raising energy up to 51%), and framework overhead (up to 10× NPU efficiency gaps) dominate edge latency.
- **Industrial Lab Signal:** Hardware-co-designed models (`Apple Foundation Models` with KV-cache sharing & flash-loaded sparse experts, `Gemma 3n` 2–3 GB footprint, `MobileLLM-Flash`, `SmallThinker-4B-A0.6B` prefetching experts from storage) optimize for memory bandwidth and flash I/O.
- **Industry Production Signal:** `TinyChat`, `MLC-LLM`, `llama.cpp`, and `ChatRTX` enable private, offline 4-bit inference on 8–64 GB consumer GPUs and edge SoCs (30 tok/s for 13B on 8 GB RTX 4070).
- **Gap Diagnosis:** Peak tokens/second benchmarks hide sustained thermally throttled throughput and battery energy cost; edge deployments must budget for memory movement and sustained heat dissipation, not peak FLOPs.

### 08. Enterprise SLM Unit Economics & Migration (`08-enterprise-slm-unit-economics-and-migration`)
- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Primary Local Anchor:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (§1, §3.2, §5, §6) and `raw-material/auto-ingested/slm-survey-2501-05465.txt` (§3.2, §4.3).
- **Academia Signal:** Parameter utilization in generalist LLMs is highly sparse per input, whereas specialized SLMs engage a higher fraction of parameters per token and achieve 10–30× lower inference FLOPs/energy/latency than 70B–175B models.
- **Industrial Lab Signal:** Micro-budget specialization (LoRA RL on a 1.5B model for ~\$9; GRPO on 7,000 math problems for ~\$42) and NVIDIA's LLM-to-SLM conversion algorithm turn agent operational logs into fine-tuned local specialists.
- **Industry Production Signal:** Despite >50% of large IT enterprises adopting AI agents, an estimated USD 57B in centralized cloud LLM infrastructure creates strong organizational inertia around singleton generalist API endpoints.
- **Gap Diagnosis:** Enterprises default to frontier LLM APIs because of integration convenience and sunk cloud contracts, spending 60–80% of agent budgets on routine steps that specialized SLMs handle at a fraction of the cost; migrating requires log instrumentation, verifier gates, and incremental fallback routing.
