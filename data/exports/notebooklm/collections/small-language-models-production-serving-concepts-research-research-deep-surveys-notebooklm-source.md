# small-language-models-production-serving-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-15`) | Files: 8

## Source: `research/deep-surveys/01-slm-architecture-and-data-efficiency.md`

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
| `Qwen3.5-9B` | 4096 | 32 | 16 / 4 

## Source: `research/deep-surveys/02-knowledge-distillation-and-synthetic-data.md`

# Deep Survey 02: Knowledge Distillation & Synthetic Data

- **Theme Slug:** `02-knowledge-distillation-and-synthetic-data`
- **Fundamental Limit:** `information`
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Primary Verified Sources:**
  - `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt` (SHA-256: `acf6eae02a56f9ce6cadb01856bbe7e10d8de216019f156f7c7bad6ee9157759`, Abstract, §1–2, Table 1, Figure 1)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, §2.1.4–2.1.5, §3.1.4–3.1.8, §3.4.1, Figure 6)

---

## 1. Core Engineering Question
How can a 14B student model (`Phi-4`) surpass its much larger teacher (`GPT-4o`) on graduate STEM and competition math—and when does distillation or synthetic data hit an information ceiling or collapse?

## 2. First-Principles Mechanism: Information Density in Linear Next-Token Prediction
Organic human text is **not** written for linear left-to-right next-token prediction. As `phi4-technical-report-2412-08905.txt` (§2.1) explains, a human math solution often states the final answer first or skips intermediate algebraic steps produced by nonlinear editing. A small model training via next-token prediction receives very little stepwise causal information from such jumps.

Synthetic data and knowledge distillation reshape the training signal around **information density per token**:
1. **Structured, gradual progression:** Every token generated by a teacher or multi-agent pipeline is conditioned on preceding tokens, turning hidden leaps into explicit step-by-step derivations.
2. **Inference-context alignment:** Rewriting web-forum facts or textbooks into structured Q&A and chat formats keeps facts in-distribution for inference-time prompts (`phi4-technical-report-2412-08905.txt` §2.1).
3. **Going beyond single-teacher imitation (`Phi-4` recipe, §2.2–2.3):**
   - **50 broad synthetic dataset types** totaling **~400B unweighted tokens**, built from curated organic web, book, and code seeds (two-stage educational and reasoning-depth filtering).
   - **Plurality-filtered difficulty balance:** Generating multiple independent answers per organic question and discarding questions with 100% agreement (too easy) or total disagreement (too hard/ambiguous), using plurality answers for rejection-sampling generations.
   - **Self-revision & instruction reversal:** Iterative rubric-guided critique loops; reversing code snippets into problem prompts and retaining only pairs with high regeneration fidelity.
   - **Execution validation & pivotal-token DPO:** Testing synthetic code through execution loops and constructing DPO preference pairs via pivotal token search.

## 3. Verified Empirical Evidence (`phi4-technical-report-2412-08905.txt` Table 1 & Figure 1; `slm-survey-2501-05465.txt` §3.1)

| Benchmark | `Phi-4` (14B) | `Phi-3` (14B) | `Qwen 2.5 14B` | `GPT-4o` (Teacher) |
|---|---:|---:|---:|---:|
| MMLU | **84.8** | 77.9 | 79.9 | 88.1 |
| GPQA | **56.1** | 31.2 | 42.9 | 50.6 |
| MATH | **80.4** | 44.6 | 75.6 | 74.6 |
| HumanEval | **82.6** | 67.8 | 72.1 | 90.6 |
| SimpleQA (factual recall) | **3.0** | 7.6 | 5.4 | 39.4 |

- **Contamination-proof fresh test (Nov 2024 AMC 10/12, Figure 1):** `Phi-4` averages **91.8 / 150** (100 runs, `t=0.5`), outperforming `GPT-4o`, `Claude 3.5 Sonnet`, and `Qwen 2.5 72B-Instruct`.
- **Shift to open-weight reasoning teachers & logit distillation (`slm-survey-2501-05465.txt` Figure 6, §3.1.4–3.1.8):**
  - Before 2025, 7 of 10 surveyed students learned from closed API teachers; from 2025 onward, 8 of 12 teachers have open weights (`DeepSeek-R1`, `QwQ-32B`, `Qwen3-235B-A22B`), enabling logit distillation and prune-then-distill derivation.
  - `OpenThoughts3` (1.2M curated long-CoT examples from >1,000 ablations) lifts a 7B model by +15.3 (AIME 2025), +17.2 (LiveCodeBench), and +20.5 (GPQA Diamond) over `DeepSeek-R1-Distill-Qwen-7B`.
  - **On-policy distillation (`On-Policy Self-Distillation`, `REOPOLD`, `SOD`):** Scoring the student's own rollouts fixes train/inference distribution mismatch (`REOPOLD` reports up to 12× higher sample efficiency; `SOD` lifts a 0.6B agent student by up to 20.86% by reweighting step-level divergence).

## 4. Failure Modes & Evidence Boundaries
- **Factual-memory deficit:** Synthetic reasoning data does not expand raw parametric memorization: `Phi-4` scores only **3.0** on SimpleQA versus `GPT-4o`'s **39.4** (

## Source: `research/deep-surveys/03-post-training-quantization-awq-fp4.md`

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
- **Reasoning-model sub-4-bit fragility:** A systematic study across 1.5B–70B reasoning models (`slm-survey-2501-05465.txt` §3.5.1) confirms **W8A8 and W4A16 are near-lossless**, whereas sub-4-bit widths carry significant accuracy risk that is *

## Source: `research/deep-surveys/04-speculative-drafting-with-slms-eagle3.md`

# Deep Survey 04: Speculative Drafting with SLMs & EAGLE-3

- **Theme Slug:** `04-speculative-drafting-with-slms-eagle3`
- **Fundamental Limit:** `feedback_or_delay`
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)
- **Primary Verified Sources:**
  - `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt` (SHA-256: `a60df2c2155c02208525083d702da9e4dabe484835e90aec4c454a215ce57a5e`, Abstract, §1–3, Figures 1–5)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, §4.2)

---

## 1. Core Engineering Question
Why does autoregressive token generation stall behind a serial memory-read delay, why did earlier feature-level drafters (`EAGLE` / `EAGLE-2`) stop improving with more training data, and how does `EAGLE-3` restore data scaling?

## 2. First-Principles Mechanism: Breaking Serial Decode Delay Losslessly
1. **Lossless speculative sampling (`eagle3-speculative-decoding-2503-01840.txt` §2.1):**
   - Standard autoregressive decoding reads all target-model weights once per output token, creating a strict serial feedback delay.
   - Speculative sampling alternates a cheap **drafting stage** (proposing `k` tokens `t_hat_{j+1:j+k}` with probabilities `p_hat`) and a parallel **verification stage** (evaluating all `k` draft tokens in one target-model forward pass).
   - Each draft token is accepted with probability `min(1, p_{j+i}(t_hat) / p_hat_{j+i}(t_hat))`; on the first rejection, a replacement is sampled from `norm(max(0, p - p_hat))` and subsequent drafts are discarded—guaranteeing the exact output distribution of the target model.

2. **Why `EAGLE` / `EAGLE-2` plateaued with more training data (§1, §2.2, Figure 1 & 4):**
   - `EAGLE` reuses the target model's top-layer features `f` (immediately before the LM head) and trains a draft layer with two losses: feature prediction loss `l_fea` and token prediction loss `l_token`.
   - `l_fea` acts as an extra constraint that restricts draft expressiveness—even with 8× more training data, `EAGLE-2`'s acceptance length barely grows (Figure 1).
   - Simply deleting `l_fea` raises the first-step acceptance rate (`0-alpha`), but causes the second-step acceptance rate (`1-alpha`) to collapse because the unconstrained step-1 draft output `a_hat_{t+1}` drifts far from the ground-truth top-layer feature `f_{t+1}` seen during training (Figure 3–4).
   - Worse, top-layer features `f` encode primarily the *next* token logits and discard deeper semantic cues needed for the *next-next* token.

3. **`EAGLE-3`'s two structural fixes (§3.1–3.2, Figure 5):**
   - **Multi-layer feature fusion:** Concatenates low (`l`), middle (`m`), and high (`h`) target-model hidden states (`3k` dims) and projects them via an FC layer to `g` (`k` dims), feeding richer multi-depth semantics into a single-layer Transformer drafter alongside sampled token embeddings.
   - **Training-time test:** Removes `l_fea` completely and simulates multi-step autoregressive rollout *during training*, feeding the draft model's own unconstrained outputs `a_{t+1}, a_{t+2}, ...` back into subsequent steps with tree-structured diagonal attention masks. This aligns training inputs with test-time rollouts and unlocks a clear data-scaling curve (Figure 1).

## 3. Verified Empirical Evidence (`eagle3-speculative-decoding-2503-01840.txt` Abstract, §1, Figure 2; `slm-survey-2501-05465.txt` §4.2)
- **Single-request latency speedup:** Up to **6.5×** speedup overall, and **~1.4×** improvement over `EAGLE-2` at batch size 1 across chat and reasoning models (e.g., Figure 2: `Vicuna-13B` 5.6×, `DeepSeek-R1-Distill-LLaMA-8B` 5.0×, `LLaMA-Instruct 3.1 8B` 4.4×, `LLaMA-Instruct 3.3 70B` 4.1× at `temperature=0`).
- **High-batch production throughput (`SGLang`):** Contrary to the assumption that speculation hurts large-batch throughput, `EAGLE-3` achieves a **1.38× (40%) throughput improvement at batch size 64** in `SGLang`.
- **Broader 2025–2026 drafting ecosystem (`slm-survey-2501-05465.txt` §4.2):**
  - `SpecForge` provides open training and drafters up to **4.48×** end-to-end speedup in `SGLang`.
  - Lossless heterogeneous-vocabulary drafting enables any off-the-shelf SLM to draft for a target with a different tokenizer (up to **2.8×** speedup).
  - Step-level reasoning speculation (`SpecReason` 1.4–3.0×, `Speculative CoT` 48–66% latency reduction, `ConfSpec` up to 2.24×, `CoSpec` arbitration) extends drafting from to

## Source: `research/deep-surveys/05-slms-for-agentic-ai-and-tool-use.md`

# Deep Survey 05: Small Language Models for Agentic AI and Tool Use

- **Slug:** `05-slms-for-agentic-ai-and-tool-use`
- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Primary Pinned Sources:**
  - `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (Belcak et al., NVIDIA Research, *Small Language Models are the Future of Agentic AI*, arXiv:2506.02153v3 — `complete_source_read`)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (Subramanian, *Small Language Models (SLMs) Can Still Pack a Punch: A Living Survey*, Edition 2026.4, arXiv:2501.05465v3, Section 4.3 & 4.4 — `selected_sections_read`)
- **Verification Lab:** `labs/lab05_slm_agentic_conversion.py`

---

## 1. Executive Summary & Core Thesis

Modern AI agents are typically wired to a single generalist Large Language Model (LLM) API endpoint. Belcak et al. (`nvidia-slm-agentic-ai-2506-02153.txt`, Sections 1–3) argue that this default is structurally misaligned with how deployed agents actually behave: once an agent decomposes a user goal into controller-orchestrated steps, most individual model calls are repetitive, narrowly scoped, and non-conversational (parsing intent, filling tool schemas, generating structured payloads, or summarizing constrained records).

The core thesis rests on three claims (`V1–V3`, Section 2.2):
1. **Sufficient Capability (`V1`):** Contemporary SLMs (working definition `WD1`: models that fit on a common consumer electronic device with practical single-user latency, typically `<10B` parameters as of 2025) already match or exceed much larger models on tool calling, instruction following, and bounded reasoning.
2. **Operational Suitability (`V2`):** Agents expose narrow, heavily prompted interfaces requiring strict schema compliance (`A4`, `A5`). A fine-tuned SLM locked to a single tool-call format avoids the cross-format drift of a generalist LLM.
3. **Economic Necessity (`V3`):** Serving a 7B SLM is **10–30× cheaper** in latency, energy consumption, and FLOPs than a 70–175B LLM (`A2`, Section 3.2), and parameter-efficient fine-tuning (LoRA/DoRA) takes a few GPU-hours rather than weeks.

Where open-domain dialogue or complex multi-step planning is genuinely required, the paper advocates **heterogeneous agentic systems** (`A6`, Section 3.6): SLMs handle routine tool invocations by default, while a frontier LLM is escalated sparingly for root planning or ambiguous exceptions.

---

## 2. Primary Source Evidence

### 2.1 Capability Parity on Agentic Subtasks
From `nvidia-slm-agentic-ai-2506-02153.txt` (Section 3.1) and `slm-survey-2501-05465.txt` (Section 4.3):
- **Salesforce xLAM-2-8B:** Achieves state-of-the-art tool-calling performance at 8B parameters, surpassing frontier models such as GPT-4o and Claude 3.5 on tool-calling benchmarks.
- **NVIDIA Nemotron-H (2B / 4.8B / 9B):** Hybrid Mamba-Transformer architectures achieving instruction-following and code-generation accuracy comparable to dense 30B LLMs at an order-of-magnitude fraction of inference FLOPs.
- **NVIDIA Hymba-1.5B:** Hybrid Mamba-attention head architecture outperforming 13B models on instruction following with **3.5×** greater token throughput than comparably sized transformers.
- **Microsoft Phi-2 (2.7B) & Phi-3 Small (7B):** Phi-2 matches 30B commonsense/code scores while running ~15× faster; Phi-3 Small matches up to 70B models of the same generation.
- **DeepSeek-R1-Distill-Qwen-7B:** Outperforms proprietary models such as Claude-3.5-Sonnet-1022 and GPT-4o-0513 on reasoning benchmarks via distillation from DeepSeek-R1.
- **Tool-N1 (7B / 14B) & Agent Distillation (`slm-survey-2501-05465.txt`, Section 4.3):** Rule-based RL with binary rewards on tool-call format and correctness yields 7B and 14B models outperforming GPT-4o on tool-use benchmarks. On BFCL for edge function calling, 1B–3B models reach **65.74%** overall accuracy, and a 350M fine-tuned model reaches **77.55%** on ToolBench.
- **EffGen (`slm-survey-2501-05465.txt`, Section 4.3):** An agent harness built for local SLMs compresses tool-calling prompts by **57%** on average and outperforms LangChain, AutoGen, and Smolagents across 13 benchmarks.

### 2.2 Open-Source Agent Replacement Estimates
Appendix B of `nvidia-slm-agentic-ai-2506-02153.txt` audits three open-source agent frameworks to estimate the fraction of LLM calls replaceable by specialized SLMs:

| Open-Source Agent | Primary Workload | Replaceable Share | Remaining LLM Calls |
| :--- | :--- | :---: | :--- |
| **MetaGPT*

## Source: `research/deep-surveys/06-heterogeneous-routing-and-cascades-routellm.md`

# Deep Survey 06: Heterogeneous Routing and Cascades (RouteLLM)

- **Slug:** `06-heterogeneous-routing-and-cascades-routellm`
- **Fundamental Limit:** `incentive_or_proxy_gap`
- **Primary Pinned Sources:**
  - `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt` (Ong et al., UC Berkeley / Anyscale / Canva, *RouteLLM: Learning to Route LLMs with Preference Data*, ICLR 2025, arXiv:2406.18665v4 — `complete_source_read`)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (Subramanian, *Small Language Models (SLMs) Can Still Pack a Punch: A Living Survey*, Edition 2026.4, arXiv:2501.05465v3, Section 4.3 & 4.4 — `selected_sections_read`)
- **Verification Lab:** `labs/lab06_heterogeneous_routing_cascades.py`

---

## 1. Executive Summary & Core Mechanism

Serving every user query with a frontier LLM guarantees high quality at prohibitive cost, whereas serving every query with a small model can cut token cost by more than **50×** (e.g., Claude-3 Haiku at \$1.25 vs. Claude-3 Opus at \$75 per 1M output tokens; `routellm-cascade-routing-2406-18665.txt`, Section 1) while failing on hard prompts.

**RouteLLM** (`routellm-cascade-routing-2406-18665.txt`, Sections 3–4) solves this with **pre-generation binary routing** rather than multi-model ensembling (LLM-Blender) or sequential cascading (FrugalGPT, AutoMix), avoiding the extra latency of invoking multiple LLMs per query. A lightweight win-prediction model estimates $P_\theta(\text{win}_s \mid q)$—the probability that a strong model $M_{\text{strong}}$ will beat a weak model $M_{\text{weak}}$ on query $q$—trained from pairwise preference data (80k Chatbot Arena battles, pruned to 65k comparisons across 64 models clustered into 10 tiers). At inference time, a single cost threshold $\alpha \in [0, 1]$ governs the route:
- Send to $M_{\text{weak}}$ if $P_\theta(\text{win}_s \mid q) < \alpha$;
- Send to $M_{\text{strong}}$ if $P_\theta(\text{win}_s \mid q) \ge \alpha$.

Because preference data is sparse (<0.1% direct pairwise overlap between any two models in raw Arena data), RouteLLM combines tier clustering with two data augmentation sources: golden-labeled multiple-choice data ($D_{\text{gold}}$, ~1,500 MMLU validation questions) and GPT-4-as-a-judge synthetic comparisons ($D_{\text{judge}}$, ~120k Nectar samples costing ~\$700 USD).

---

## 2. Primary Source Evidence

### 2.1 Evaluation Metrics (`routellm-cascade-routing-2406-18665.txt`, Section 3.2)
- **Strong-Model Call Rate $c(M_{R_\alpha})$:** Fraction of queries routed to $M_{\text{strong}}$.
- **Performance Gap Recovered ($\text{PGR}$):** $\frac{r(M_{R_\alpha}) - r(M_w)}{r(M_s) - r(M_w)}$, measuring how much of the quality gap between weak and strong models is recovered.
- **Average Performance Gap Recovered ($\text{APGR}$):** Area under the PGR vs. strong-call-rate curve across 10 discretized cost budgets. Random routing achieves $\text{APGR} \approx 0.500$.
- **Call-Performance Threshold ($\text{CPT}(x\%)$):** Minimum percentage of strong-model calls required to achieve $x\%$ PGR.

### 2.2 Benchmark Performance & Cost Savings (GPT-4 vs. Mixtral-8x7B)
Using `gpt-4-1106-preview` (estimated average **\$24.7 / 1M tokens** given 95 input tokens at \$10/M and 264 output tokens at \$30/M, Appendix D) and `Mixtral-8x7B` (**\$0.24 / 1M tokens**):

| Benchmark | Training Data | Best Router | CPT(50%) | CPT(80%) | APGR (vs Random ~0.50) | Cost Saving Ratio at CPT(50%) / CPT(80%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **MT Bench** (Table 1, 6) | $D_{\text{arena}} + D_{\text{judge}}$ | Matrix Factorization | **13.40%** (95% GPT-4 quality) | **31.31%** | **0.802** (+60.4%) | **3.66×** / **2.49×** |
| **5-shot MMLU** (Table 2, 6) | $D_{\text{arena}} + D_{\text{gold}}$ | SW Ranking / Matrix Fac. | **35.40%** (92% GPT-4 quality) | **71.40%** | **0.603** (+20.7%) | **1.41×** / **1.14×** |
| **8-shot GSM8K** (Table 3, 6) | $D_{\text{arena}} + D_{\text{judge}}$ | Causal LLM (Llama-3-8B) | **33.64%** (87% GPT-4 quality) | **63.26%** | **0.622** (+25.3%) | **1.49×** / **1.27×** |

### 2.3 Zero-Retraining Model Transfer & Routing Overhead
- **Cross-Model Generalization (Table 4):** Without retraining, the same $D_{\text{arena}} + D_{\text{judge}}$ routers transfer to unseen pairs on MT Bench:
  - *Claude 3 Opus / Claude 3 Sonnet:* Matrix Factorization reaches `CPT(80%) = 36.43%` (APGR `0.762`, +54.6% over random `0.493`); SW Ranking reaches `APGR = 0.772` (+56.6%).
  - *Llama 3.1 70B / Llama 3.1 8B:

## Source: `research/deep-surveys/07-on-device-and-edge-slm-serving.md`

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
- **SmallThinker (4B-A0.6B):** Designed for CPU + SSD-backed inference, exceeding 

## Source: `research/deep-surveys/08-production-slm-unit-economics-and-slos.md`

# Deep Survey 08: Production SLM Unit Economics and SLOs

- **Slug:** `08-production-slm-unit-economics-and-slos`
- **Fundamental Limit:** `waiting_or_movement`
- **Primary Pinned Sources:**
  - `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (Belcak et al., NVIDIA Research, *Small Language Models are the Future of Agentic AI*, arXiv:2506.02153v3, Sections 3.2, 4.2, 5 — `complete_source_read`)
  - `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt` (Ong et al., *RouteLLM*, ICLR 2025, Sections 1, 5.4, 5.5, Appendix D — `complete_source_read`)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (Subramanian, *SLMs Can Still Pack a Punch*, Edition 2026.4, Sections 2.1.10, 3.5.2, 4.1, 4.3, 4.4 — `selected_sections_read`)
- **Verification Lab:** `labs/lab08_production_slm_unit_economics.py`

---

## 1. Executive Summary & Core Economics

Production serving economics are not determined by parameter count alone; they are governed by **GPU residency, memory-movement latency, batch saturation, and Service Level Objective (SLO) headroom** (Time-to-First-Token `TTFT` and Time-Per-Output-Token `TPOT`).

A 7B–9B SLM fits completely inside a single datacenter GPU (e.g., a 24 GB A10G or L4, or an 80 GB A100/H100) with zero cross-GPU tensor-parallel all-reduce synchronization, leaving ample VRAM for large KV-cache pools and high continuous-batching concurrency. By contrast, a 70B–175B dense LLM requires multi-GPU sharding (e.g., 4×–8× 80 GB GPUs), paying both higher hourly hardware cost and inter-GPU communication latency on every layer (`nvidia-slm-agentic-ai-2506-02153.txt`, Section 3.2).

As a result, serving a 7B SLM is **10–30× cheaper** in latency, energy consumption, and FLOPs than a 70–175B LLM (`nvidia-slm-agentic-ai-2506-02153.txt`, Section 3.2), and commercial API spreads reach **50×–100×** (e.g., Mixtral-8x7B at **\$0.24 / 1M tokens** vs. GPT-4 at **\$24.7 / 1M tokens** in `routellm-cascade-routing-2406-18665.txt`, Section 5.4 & Appendix D; Claude-3 Haiku at **\$1.25 / 1M output tokens** vs. Opus at **\$75 / 1M output tokens**, Section 1).

---

## 2. Primary Source Evidence

### 2.1 Single-GPU Residency & Throughput Multipliers
- **10–30× Serving Advantage (`nvidia-slm-agentic-ai-2506-02153.txt`, Section 3.2):** A 7B SLM avoids cross-GPU and cross-node parallelization overhead, lowering both direct inference cost (FLOPs, energy, latency) and cluster maintenance expense.
- **Single-A10G Long-Context Fit (`slm-survey-2501-05465.txt`, Section 3.5.2 & 2.1.10):** `Nemotron Nano 2` (9B hybrid Mamba-2 + 4 attention layers, pruned/distilled from 12B) fits **128K-token inference on a single A10G GPU** and delivers up to **6× higher throughput** than Qwen3-8B at 8K input / 16K output.
- **Dense Parameter Utilization (`nvidia-slm-agentic-ai-2506-02153.txt`, Section 3.2):** Large monolithic LLMs exhibit sparse per-input activation patterns, meaning many parameters incur memory-movement cost without contributing materially to the output; SLMs show less wasted activation capacity per token moved.
- **Router & Orchestration Cost Floor (`routellm-cascade-routing-2406-18665.txt`, Section 5.5, Table 7):** A single NVIDIA L4 VM (\$0.80/hr) serves a Matrix Factorization router at **155.16 req/s** (\$3.32 per 1M requests) and a BERT router at **69.62 req/s** (\$3.19 per 1M requests)—adding less than **0.4%** even for the slowest CPU router (\$39.26 / 1M requests) relative to frontier generation cost.

### 2.2 The Utilization Trap (Alternative View `AV2`)
Belcak et al. explicitly acknowledge (`nvidia-slm-agentic-ai-2506-02153.txt`, Section 4.2) that per-token FLOP savings can be erased by **low GPU utilization and fixed MLOps overhead**:
- **`CA3` Utilization & Load Balancing:** A dedicated endpoint for a single narrow specialist SLM sees bursty, low average QPS, causing idle GPUs to cost more per actual token served than a heavily multiplexed generalist LLM API.
- **`CA4` Setup & Talent Cost:** Dedicated inference infrastructure setup and engineering upkeep can dominate total cost of ownership (TCO) at low request volumes.
- **Architectural Mitigations (`A12`, `A13` & `slm-survey-2501-05465.txt`, Section 7):** Multi-tenant adapter serving (**S-LoRA**, serving thousands of LoRA adapters on a shared base SLM) and modular distributed inference schedulers (**NVIDIA Dynamo**) restore high GPU utilization across heterogeneous specialist workloads without dedicating separate GPUs per skill.

### 2.3 Test-T
