# Evidence Findings Catalog (`small-language-models-production-serving-concepts-research`)

- **Review Gate:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Pinned Ledger:** [`papers/findings-ledger.json`](findings-ledger.json) — 13 SHA-256-verified entries (7 primary arXiv ingested files + 6 frontier sources)
- **Purpose:** Summarize all 13 pinned Small Language Models & Production Serving findings across **3 Lenses** (`academia`, `industrial_lab`, `industry`) and the **6 Fundamental Limits**, highlighting concrete architecture, quantization, speculative decoding, routing, edge, and unit-economics trade-offs.

---

## 1. Distribution Across Lenses & Fundamental Limits

### By Lens (`13` entries)
| Lens | Count | Pinned Entries |
| :--- | :---: | :--- |
| **`academia`** (Surveys, Quantization Theory & Routing Benchmarks) | 4 | `arxiv-2501-05465-slm-living-survey`, `arxiv-2306-00978-awq-quantization`, `arxiv-2406-18665-routellm-cascade-routing`, `frontier-05-slm-llm-routing-and-cascades` |
| **`industrial_lab`** (Model Recipes, Speculative Drafting & Agentic Thesis) | 5 | `arxiv-2412-08905-phi4-technical-report`, `arxiv-2503-01840-eagle3-speculative-decoding`, `arxiv-2506-02153-nvidia-slm-agentic-ai`, `arxiv-2506-02153-abstract-metadata`, `frontier-01-gemma4-ministral3-granite42-landscape` |
| **`industry`** (Production Formats, Edge Runtimes & Unit Economics) | 4 | `frontier-02-llamacpp-gguf-quantization`, `frontier-03-powerinfer-mlc-llm-edge-runtimes`, `frontier-04-torchao-llm-compressor-fp4-int4`, `frontier-06-enterprise-slm-unit-economics` |

### By Fundamental Limit (`13` entries)
| Fundamental Limit | Count | Core SLM & Serving Constraint | Pinned Entries |
| :--- | :---: | :--- | :--- |
| **`information`** | 3 | Synthetic data signal-to-noise vs. teacher error; 1% salient activation channels lost under naive RTN quantization | `arxiv-2412-08905-phi4-technical-report`, `arxiv-2306-00978-awq-quantization`, `frontier-02-llamacpp-gguf-quantization` |
| **`incentive_or_proxy_gap`** | 3 | Centralized $57B LLM capex vs. narrow agentic subtasks; router preference proxies failing under OOD shift | `arxiv-2506-02153-nvidia-slm-agentic-ai`, `arxiv-2506-02153-abstract-metadata`, `arxiv-2406-18665-routellm-cascade-routing` |
| **`sample_support`** | 2 | Token-budget overtraining (11T–36T) and hybrid layer/MoE design to compress long-context KV state | `arxiv-2501-05465-slm-living-survey`, `frontier-01-gemma4-ministral3-granite42-landscape` |
| **`feedback_or_delay`** | 2 | Multi-step autoregressive draft drift in speculative decoding; sequential cascade latency & closed-loop System-1 failure | `arxiv-2503-01840-eagle3-speculative-decoding`, `frontier-05-slm-llm-routing-and-cascades` |
| **`boundary_constraint`** | 2 | Hard 8–24 GB VRAM/RAM ceilings, mobile thermal throttling, and NPU prefill/decode asymmetry | `frontier-03-powerinfer-mlc-llm-edge-runtimes`, `frontier-04-torchao-llm-compressor-fp4-int4` |
| **`waiting_or_movement`** | 1 | Memory-bandwidth decode bottleneck, multi-GPU tensor-parallel all-reduce overhead, and idle-GPU QPS breakeven | `frontier-06-enterprise-slm-unit-economics` |

---

## 2. Core SLM & Production Serving Trade-Off Matrices

### Matrix A: Architecture, Data Efficiency & Low-Bit Compression
| Mechanism | Baseline | Frontier Evolution | Measured / Verified Delta | Where It Breaks | Pinned Sources |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Long-Context Architecture** | Uniform dense GQA transformer | **Hybrid Attention/SSM & Small-Active MoE** (Gemma 4, Granite 4.0, Nemotron Nano 2, Qwen3.5) | 15/28 mid-2025+ releases use hybrid/MoE; fits 128K context on single A10G (Nemotron Nano 2 9B) or 2–3 GB (Gemma 3n E2B/E4B) | Runtimes without Mamba-2/DeltaNet kernels fall back to dense variants; vendor cards unverified | `slm-survey-2501-05465.txt`; `01-gemma4-ministral3-granite42-slm-landscape.md` |
| **Distillation & Synthetic Data** | Web-dominated pretraining / naive teacher distillation | **Plurality-Filtered Synthetic Curriculum** (Phi-4 14B) + **Cascade Distillation** (Ministral 3) | Phi-4 (14B) surpasses its teacher GPT-4o on GPQA and MATH | Unfiltered synthetic data propagates teacher errors; gains center on STEM/reasoning over broad recall | `phi4-technical-report-2412-08905.txt`; `01-gemma4-ministral3-granite42-slm-landscape.md` |
| **4-Bit & Sub-4-Bit Quantization** | FP16 weights (~1 FLOP/Byte decode) or naive RTN INT3/INT4 | **AWQ W4A16**, **MXFP4 / NVFP4** (gpt-oss-20b, Inkling 2 Mini), **1.58-bit Ternary** (BitNet, EdgeRazor) | OPT-6.7B INT3 PPL drops `23.54 -> 11.39`; TinyChat reaches `3.2–3.3x` speedup; MXFP4 fits 20B MoE in 16 GB | Over-scaling (`s=4`) inflates `Delta` in 21.2% of groups; sub-4-bit hurts reasoning SLMs most on small models | `awq-activation-aware-quantization-2306-00978.txt`; `02-llamacpp-gguf-quantization.md`; `04-torchao-llm-compressor-fp4-int4.md` |

### Matrix B: Acceleration, Routing, Edge & Production Unit Economics
| Regime | Baseline | Frontier Evolution | Measured / Verified Delta | Where It Breaks | Pinned Sources |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Speculative Decoding** | Autoregressive target decoding or EAGLE-2 feature regression | **EAGLE-3**: Direct token prediction + multi-layer fusion + training-time test | Up to `6.5x` latency speedup (`~1.4x` over EAGLE-2) and `1.38x` high-batch throughput | Removing feature loss without training-time test causes step-2 drift; OOD shift can push speedup `< 1.0x` | `eagle3-speculative-decoding-2503-01840.txt` |
| **Agentic & Cascade Routing** | Monolithic frontier LLM API on every turn | **Heterogeneous SLM-Default / LLM-Fallback** (RouteLLM, AgentRouter, Switchcraft, AnyS1) | `>2x` cost cut (RouteLLM); `72%` cost cut at `97.3%` quality (AgentRouter); `75–91%` episode cost cut (AnyS1) | OOD shift drops unaugmented router below random; zero-shot System-1 fails closed-loop & shows swap/CALM bias | `nvidia-slm-agentic-ai-2506-02153.txt`; `routellm-cascade-routing-2406-18665.txt`; `05-slm-llm-routing-and-cascades.md` |
| **Edge & Production Serving** | Cloud-only 70B–175B multi-GPU TP endpoints | **Single-GPU 7B–8B SLMs** (`10–30x` cheaper) + **Flash-Prefetched Edge MoE** (`SmallThinker`, `TinyChat`) | `10–30x` lower FLOPs/energy/latency; `~$9–$42` RL specialization; `30 tok/s` 13B on 8 GB laptop GPU | Low QPS inverts dedicated GPU savings vs. serverless API; iPhone 16 Pro halves throughput in 2 thermal iterations | `03-powerinfer-mlc-llm-edge-runtimes.md`; `06-enterprise-slm-unit-economics.md` |

---

## 3. Complete 13-Entry Pinned Ledger Index

| # | `paper_id` | Lens | Fundamental Limit | Pinned Local Source | SHA-256 (prefix) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `arxiv-2501-05465-slm-living-survey` | `academia` | `sample_support` | `raw-material/auto-ingested/slm-survey-2501-05465.txt` | `96300574940a` |
| 2 | `arxiv-2412-08905-phi4-technical-report` | `industrial_lab` | `information` | `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt` | `acf6eae02a56` |
| 3 | `arxiv-2306-00978-awq-quantization` | `academia` | `information` | `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` | `1caf3363986e` |
| 4 | `arxiv-2503-01840-eagle3-speculative-decoding` | `industrial_lab` | `feedback_or_delay` | `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt` | `a60df2c2155c` |
| 5 | `arxiv-2506-02153-nvidia-slm-agentic-ai` | `industrial_lab` | `incentive_or_proxy_gap` | `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` | `b402a1964717` |
| 6 | `arxiv-2506-02153-abstract-metadata` | `industrial_lab` | `incentive_or_proxy_gap` | `raw-material/auto-ingested/https-arxiv-org-abs-2506-02153.txt` | `8c1d3df01478` |
| 7 | `arxiv-2406-18665-routellm-cascade-routing` | `academia` | `incentive_or_proxy_gap` | `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt` | `fb43c19b4091` |
| 8 | `frontier-01-gemma4-ministral3-granite42-landscape` | `industrial_lab` | `sample_support` | `raw-material/frontier-sources/01-gemma4-ministral3-granite42-slm-landscape.md` | `d0b944df151b` |
| 9 | `frontier-02-llamacpp-gguf-quantization` | `industry` | `information` | `raw-material/frontier-sources/02-llamacpp-gguf-quantization.md` | `c9e0a61b15eb` |
| 10 | `frontier-03-powerinfer-mlc-llm-edge-runtimes` | `industry` | `boundary_constraint` | `raw-material/frontier-sources/03-powerinfer-mlc-llm-edge-runtimes.md` | `ed85cc3f89c4` |
| 11 | `frontier-04-torchao-llm-compressor-fp4-int4` | `industry` | `boundary_constraint` | `raw-material/frontier-sources/04-torchao-llm-compressor-fp4-int4.md` | `9d73b30ce062` |
| 12 | `frontier-05-slm-llm-routing-and-cascades` | `academia` | `feedback_or_delay` | `raw-material/frontier-sources/05-slm-llm-routing-and-cascades.md` | `70717bf67141` |
| 13 | `frontier-06-enterprise-slm-unit-economics` | `industry` | `waiting_or_movement` | `raw-material/frontier-sources/06-enterprise-slm-unit-economics.md` | `a85cad0ebbec` |
