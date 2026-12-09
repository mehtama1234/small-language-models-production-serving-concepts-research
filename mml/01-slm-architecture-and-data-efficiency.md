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
