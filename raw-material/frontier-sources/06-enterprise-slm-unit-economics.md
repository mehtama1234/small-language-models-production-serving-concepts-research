# Frontier Source 06: Enterprise SLM Unit Economics and Heterogeneous Agentic Deployment

- **Provenance / Local Primary Anchors:**
  - `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (SHA-256: `b402a1964717b246b462671a85e3f70a771a438b0cf2813cf13467447ef5f130`, §1, §2, §3.2, §3.3)
  - `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt` (SHA-256: `fb43c19b4091b3e3f196409d1a93aea2ee9cb679e08fe0edd33b7788c1ea5951`, §1)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, §3.2, §4.3, §4.4)
- **Inspection Scope:** `selected_sections_read`
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)

## Key Verified Findings

1. **Direct serving cost & FLOPs/energy ratio (NVIDIA SLM §3.2; RouteLLM §1):**
   - Serving a **7B SLM is 10–30× cheaper** in latency, energy consumption, and FLOPs than serving a **70B–175B LLM** (`nvidia-slm-agentic-ai-2506-02153.txt` §3.2).
   - Commercial API pricing spreads exceed **50×** across tiers—for example, RouteLLM §1 cites Claude-3 Haiku at **\$1.25** vs. Opus at **\$75** per 1M output tokens.
   - Because SLMs require little or no tensor/pipeline parallelization across multiple GPUs and nodes, infrastructure operations and inter-GPU communication overhead drop alongside raw compute.

2. **Fine-tuning & RL specialization economics (NVIDIA SLM §3.2–3.3; SLM Survey §3.2):**
   - LoRA/DoRA or full-parameter fine-tuning of SLMs requires only a **few GPU-hours**, allowing teams to fix formatting bugs, add narrow tool skills, or comply with regional rules overnight rather than over weeks.
   - Rule-based RL (GRPO) on a 1.5B distilled model over 7,000 math problems ran on four A40 GPUs for 24 hours for approximately **\$42** (raising AMC23 from 63% to 80%), while LoRA-based RL on a 1.5B model reached 43.33% Pass@1 on AIME24 for approximately **\$9** (`slm-survey-2501-05465.txt` §3.2).

3. **Why monolithic LLM APIs persist despite the unit-economics gap (NVIDIA SLM §1, §2.3, §3.4):**
   - Centralized generalist LLM hosting reflects an estimated **USD 57B** in cloud capital investment designed around singleton generalist endpoints (`nvidia-slm-agentic-ai-2506-02153.txt` §1).
   - Meanwhile, enterprise agents decompose workflows into narrow, repetitive, schema-bound tool calls and parsers. Frontier-only agent trajectories spend **60–80%** of their token budget on steps that smaller models handle equally well (`slm-survey-2501-05465.txt` §4.3).
   - Operational logs from LLM-backed agents provide a natural data flywheel to distill and fine-tune specialized SLMs, migrating workloads from LLM-monolith to heterogeneous SLM-default / LLM-fallback systems.

## Evidence Boundary
- Cloud pricing and hardware depreciation vary by provider, utilization, and batch size; all cost ratios cited here are directly pinned to the local papers rather than live cloud rate cards.
