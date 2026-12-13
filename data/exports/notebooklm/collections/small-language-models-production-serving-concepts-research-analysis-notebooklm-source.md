# small-language-models-production-serving-concepts-research — Collection: analysis

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-13`) | Files: 1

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
