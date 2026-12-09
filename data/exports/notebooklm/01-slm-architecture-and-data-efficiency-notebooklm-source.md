# small-language-models-production-serving-concepts-research — SLM Architecture & Data Efficiency

# Deep Survey 01: SLM Architecture & Data Efficiency

- **Theme Slug:** `01-slm-architecture-and-data-efficiency`
- **Fundamental Limit:** `sample_support`
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Primary Verified Sources:**
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, Table 1–2, Figure 3, §2.1, §3.4.2–3.4.3, §3.5.2)
  - `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (SHA-256: `b402a1964717b246b462671a85e3f70a771a438b0cf2813cf13467447ef5f130`, §2.1, §3.1, §3.2)
  - `raw-material/frontier-sources/01-gemma4-ministral3-granite42-slm-landscape.md`

---

## 1. Core Engineering Question
Why do modern 1B–14B Small Language Models (SLMs) match or surpass 30B–70B dense LLMs from one to two generations earlier on coding, math, and instruction following—and what architectural and data-support changes actually drive that gain?

## 2. First-Principles Mechanism: Sample Support & Active Capacity
Classical compute-optimal training balances parameter count and token count to minimize pretraining FLOPs. Production serving, however, amortizes training over millions of inference calls where **serving cost scales with active parameters and KV-cache footprint**, not training tokens. Consequently, modern SLM design shifts the bottleneck along two axes:

1. **Over-training & curated sample support:**
   - Instead of stopping at a compute-optimal token ratio, SLM families push far higher token-to-parameter ratios with curated mixtures. `Llama-3-8B` trained on **15T tokens** vs `Llama-2-7B`'s **1.8T tokens** (`slm-survey-2501-05465.txt` §2.1.2). `Qwen3` (0.6B–14B) trained on **36T tokens** (double `Qwen2.5`'s 18T) across 119 languages, enabling `Qwen3-1.7B/4B/8B/14B` to match `Qwen2.5-3B/7B/14B/32B` (§2.1.1). `SmolLM2` (135M–1.7B) trained on **11T tokens** with staged curricula (`FineMath`, `Stack-Edu`, `SmolTalk`), and `SmolLM3-3B` trained on **11.2T tokens** (§2.1.7).
   - Data curation also substitutes for raw token volume: `MobileLLM-R1` trains sub-billion models on ~2T curated open tokens (4.2T after resampling—only **11.7%** of Qwen3's token budget), with its 950M model reaching 15.5 on AIME vs 0.3 for `SmolLM2-1.7B` (§3.4.3). `Nemotron-CLIMB` optimizes semantic web mixtures (`ClimbMix` 400B tokens), beating `Llama-3.2-1B` by 2.0% and adding 5% on targeted domains (§3.4.2).

2. **Hybrid layer interleaving, KV-cache compression, and small-active MoE:**
   - Uniform dense transformers (Table 1 of `slm-survey-2501-05465.txt`) suffer linear KV-cache growth with sequence length across every layer.
   - In 2025–2026 (Table 2 and Figure 3), **7 of 13** task-agnostic SLMs interleave layer types, and **15 of 28** releases from mid-2025 onward use hybrid SSM/linear-attention or small-active MoE designs:
     - **Local + global attention:** `Gemma 3 4B` uses 5 local : 1 global attention (window 1024, 128K context); `Gemma 4 E4B` uses 35 local + 7 global layers (window 512, 2 KV heads, 128K context).
     - **Linear attention / Mamba-2 hybrids:** `Qwen3.5-9B` interleaves 24 Gated DeltaNet + 8 attention layers (262K context); `Nemotron Nano 9B v2` uses 27 Mamba-2 + 4 attention + 25 MLP layers (fitting 128K-token inference on a single A10G GPU with up to 6× higher throughput than `Qwen3-8B`, §3.5.2); `Granite 4.0` uses 36 Mamba-2 + 4 attention layers (§2.1.8); `NVIDIA Hymba-1.5B` delivers 3.5× greater token throughput than comparably sized transformers (`nvidia-slm-agentic-ai-2506-02153.txt` §3.1).
     - **Small-active MoE & nested embeddings:** `gpt-oss-20b` activates 4 of 32 experts per token; `Gemma 4 26B A4B` activates 4B parameters per token and beats dense `Gemma 4 12B` on every reported benchmark except Tau2 (§2.1.6); `Gemma 3n` uses a MatFormer nested layout with per-layer embedding caching to run 5B/8B raw parameters inside 2–3 GB memory footprints (§2.1.6, §4.5).
     - **Prune-then-distill family derivation:** `Ministral 3` (3B/8B/14B) uses Cascade Distillation from Mistral Small 3.1 (§2.1.3), and `Nemotron Nano 2` prunes a 12B hybrid pretrained on 20T tokens down to 9B (§3.5.2).

## 3. Empirical Anchor Table (Verified from `slm-survey-2501-05465.txt` Table 2)

| Model | Hidden Dim | Layers | Heads / KV Heads | Max Context | Vocab | Layer Mix |
|---|---:|---:|---|---:|---:|---|
| `Qwen3-4B` | 2560 | 36 | 32 / 8 | 40,960 | 151,936 | Uniform attention |
| `Qwen3.5-9B` | 4096 | 32 | 16 / 4 | 262,144 | 248,320 | 24 Gated DeltaNet + 8 attention |
| `Gemma 4 E4B` | 2560 | 42 | 8 / 2 | 131,072 | 262,144 | 35 local (w=512) + 7 global |
| `Phi-4-mini` | 3072 | 32 | 24 / 8 | 131,072 | 200,064 | Uniform attention |
| `Ministral 3 8B` | 4096 | 34 | 32 / 8 | 262,144 | 131,072 | Uniform attention |
| `Nemotron Nano 9B v2` | 4480 | 56 | 40 / 8 | 131,072 | 131,072 | 27 Mamba-2 + 4 attention + 25 MLP |
| `gpt-oss-20b` | 2880 | 24 | 64 / 8 | 131,072 | 201,088 | 12 local + 12 global; MoE 32 experts top-4 |

## 4. Failure Modes & Evidence Boundaries
- **Sample-support saturation:** Over-training a tiny parameter budget eventually hits diminishing returns and cannot store broad long-tail world facts without external retrieval (e.g., `RETRO-7.5B` matches GPT-3 175B only by attaching an external text database, `nvidia-slm-agentic-ai-2506-02153.txt` §3.1).
- **Runtime & kernel lag:** Hybrid SSM/linear-attention models require specialized kernels; IBM explicitly ships dense `Granite 4.0 Micro` variants for runtimes without Mamba-2 support (`slm-survey-2501-05465.txt` §2.1.8).
- **Effective-size comparison caveats:** `slm-survey-2501-05465.txt` §5 warns that benchmark parity against older or estimated-size LLMs can conflate superior data curation and test-time compute with raw architectural efficiency.

---

# SLM Architecture & Data Efficiency

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** practice, memory, shortcut, budget, lookup

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a compact language model with ten times fewer weights match a giant model from two years earlier on coding and math?

A small model closes the gap through far more curated practice and leaner memory shortcuts during reading. Instead of checking every past word at every layer, it mixes short local windows with a few wide checks to stay inside a tight memory budget. That trick breaks down when a task demands rare trivia lookup that cannot fit inside a tiny weight budget.

## 5-Rung Why-Ladder (Fundamental Limit: `sample_support`)
1. **What changed:** Modern 1B–14B SLMs replace uniform dense attention stacks and compute-optimal token budgets with heavily over-trained curated corpora (11T–36T tokens) and hybrid layer layouts (local/global attention, Gated DeltaNet, Mamba-2, or small-active MoE).
2. **Why it helps:** Curated multi-trillion-token practice packs dense task patterns into every active weight, while interleaving local windows or linear-state layers cuts the per-token KV-cache bytes that must be stored and streamed at long context.
3. **Why that matters:** Production serving is paid per inference token rather than per training token, so shifting effort into training sample_support and compact state lets a 3B–9B model fit on a single 16–24 GB GPU at 128K–262K context.
4. **Simple picture:** A pocket field guide revised ten times by master editors beats a dusty five-volume encyclopedia on everyday repairs, as long as you keep a slim index instead of photocopying every page you read.
5. **What would disprove it:** Train a hybrid-layer 4B model and a uniform 4B model on identical curated token counts and measure sustained 128K-context throughput and benchmark scores; if the hybrid shows no KV-memory or throughput gain, or if tripling curated tokens yields zero gain on held-out coding and math, the explanation fails.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A seasoned line cook working from a compact, heavily practiced station with a short ticket rail outperforms a novice chef surrounded by ten shelves of rarely used appliances.
- **Where the analogy breaks:** A human cook can ask a colleague or open a recipe book on the fly, whereas a standalone SLM's fixed weight count caps how many rare world facts it can recall without external retrieval.
- **Boundary / counterexample:** When a workload requires recalling obscure long-tail facts or relies on serving runtimes that lack optimized Mamba-2/linear-attention kernels, dense models or external retrieval (e.g., RETRO) are still required.
- **Transfer puzzle:** A mobile engineering team needs a 128K-context code assistant that runs on a 16 GB workstation GPU and handles 10x more daily queries than training cost. *Should they pick a uniform 14B dense transformer trained on 2T tokens or a 9B hybrid local/linear-attention model trained on 20T curated tokens, and what runtime risk must they verify first?*
  - *Strong answer:* Chooses the 9B over-trained hybrid because curated sample support boosts coding skill without adding decode FLOPs and hybrid layers cap 128K KV-cache memory, while checking whether the target serving runtime has optimized kernels for its non-attention layers.
  - *Common misconception:* Assumes the 14B dense model is always better because more parameters automatically dominate regardless of training token support or KV-cache memory.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Over-training beyond Chinchilla ratio** (giving a small model far more curated practice tokens to minimize serving cost rather than training cost), **Hybrid SSM / Local-Global Attention** (mixing short local windows or running-summary layers with a few wide full-attention checks), **KV-Cache Footprint** (the working memory stored for earlier tokens during long-context reading), **Small-Active Mixture-of-Experts (MoE)** (activating only a small slice of total weights per token to stay within the compute budget)
- **Source:** `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792…`)
- **What proof does not establish:** Vendor-reported model-card scores in the living survey (e.g., Qwen3.5-9B, Gemma 4) have not been independently reproduced, and effective-size parity does not hold constant test-time compute or training token budgets.
