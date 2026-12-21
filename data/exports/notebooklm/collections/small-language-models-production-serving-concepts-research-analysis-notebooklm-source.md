# small-language-models-production-serving-concepts-research — Collection: analysis

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-21`) | Files: 2

## Source: `analysis/survey/sota-taxonomy-problems-and-solutions.md`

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
- **Local Sources:** `raw-material/auto-ingested/slm-survey-2501-05

## Source: `analysis/survey/themes-and-3-lens-survey.md`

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
- **Industrial Lab Signal:** `Phi-4` (14B) builds ~400B synthetic tokens across 50 dataset
