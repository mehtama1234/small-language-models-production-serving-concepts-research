# Production SLM Unit Economics and SLOs

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** batch, queue, idle, waiting, budget

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why can a small model running on one chip cut serving bills by ten to thirty times at high traffic, yet cost more per answer than a shared big model when traffic is slow?

A small model fits on one chip with no cross-chip waiting, so packing many requests into one batch slashes cost per word under a strict speed budget. Once traffic fills the chip, however, extra requests pile up in a queue and break response-time promises. And if traffic is too low, paying for an idle dedicated chip costs more per word than a shared pay-per-use service.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Host a 7B-9B small language model on a single GPU with continuous batching and multi-adapter sharing (such as S-LoRA or modular schedulers like Dynamo) instead of sharding a 70B-175B dense model across 4 to 8 GPUs.
2. **Why it helps:** Fitting all weights on one GPU eliminates cross-GPU all-reduce communication latency, moves roughly 10 times fewer weight bytes from memory per decode step, and leaves more memory for concurrent KV-cache slots so larger batches share one weight read.
3. **Why that matters:** It removes two physical waiting-and-movement bottlenecks—inter-GPU synchronization and massive weight streaming per token—driving a 10 to 30 times drop in saturated unit cost while staying inside interactive P99 TTFT and TPOT SLOs.
4. **Simple picture:** Running a nimble 12-seat shuttle van instead of a 100-seat tour bus: when commuters fill the van every five minutes, cost per rider plunges and boarding is fast, but running a private van for one rider an hour costs more than buying a single bus ticket.
5. **What would disprove it:** Benchmark a single-GPU 8B SLM against a multi-GPU 70B LLM across a QPS sweep while enforcing fixed P99 TTFT and TPOT SLOs; if the SLM fails to deliver lower $/1M tokens at SLO-compliant saturation, or if actual production QPS sits below the idle-GPU break-even point against a serverless API, self-hosting the SLM loses.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Owning a dedicated commercial espresso machine versus buying coffee by the cup: fixed hourly ownership beats per-cup pricing only once daily cup volume passes the break-even line, and overloading the machine creates a long customer queue.
- **Where the analogy breaks:** An espresso machine makes one drink at a time, whereas a GPU serves a batch of requests in parallel by amortizing a single weight read across the whole batch until compute or memory saturates.
- **Boundary / counterexample:** Dedicated single-GPU SLM hosting loses on unit economics when average traffic is too low to amortize fixed GPU and engineering costs (AV2), or when an SLM requires vastly longer test-time reasoning chains whose memory-access cost erases the per-token price gap.
- **Transfer puzzle:** A startup deploys three separate fine-tuned 8B models on three dedicated 24 GB cloud GPUs ($1/hr each), but each model only receives 1 request per minute during business hours and zero overnight. *Predict whether their effective $/1M tokens will beat a $1/1M-token serverless API, explain why, and name the serving architecture change that fixes the unit economics.*
  - *Strong answer:* Predicts that dedicated GPUs will be far more expensive per million tokens due to near-zero utilization (idle-GPU cost inversion), and recommends consolidating all three specialists as shared-base LoRA adapters (e.g., S-LoRA) on a single autoscaled GPU or using a pay-per-token endpoint until QPS crosses break-even.
  - *Common misconception:* Assumes an 8B model is always 10-30x cheaper to self-host than a larger API regardless of request volume or GPU utilization.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Time-to-First-Token (TTFT) & Time-Per-Output-Token (TPOT)** (the two halves of the user speed budget: waiting for the first word (queue plus prompt read) and the pace of each following word), **Continuous Batching Saturation** (the batch size where grouping more requests stops lowering cost safely because queue waiting breaks latency promises), **Single-GPU Residency vs. Tensor Parallelism** (keeping all weights on one chip instead of splitting them across multiple chips that must wait on each other every layer), **Idle-GPU Cost Inversion (AV2 / CA3)** (the low-traffic zone where paying hourly for an underused specialist GPU costs more per token than a shared generalist API)
- **Source:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (SHA-256: `b402a1964717b246…`)
- **What proof does not establish:** The 10-30x cost advantage in Section 3.2 is a literature synthesis across latency, energy, and FLOPs rather than a single controlled P99 SLO benchmark, and Section 4.2 explicitly notes that the utilization and MLOps break-even against centralized APIs is case-specific.
