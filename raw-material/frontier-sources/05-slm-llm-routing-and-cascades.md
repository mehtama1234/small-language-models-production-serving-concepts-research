# Frontier Source 05: SLM + LLM Routing, Cascades, and System-1 Decision Models

- **Provenance / Local Primary Anchors:**
  - `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt` (SHA-256: `fb43c19b4091b3e3f196409d1a93aea2ee9cb679e08fe0edd33b7788c1ea5951`, ICLR 2025, arXiv:2406.18665v4)
  - `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (SHA-256: `b402a1964717b246b462671a85e3f70a771a438b0cf2813cf13467447ef5f130`, §2.3, §3.2)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, §4.3, §4.4)
- **Inspection Scope:** `selected_sections_read`
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)

## Key Verified Findings

1. **Preference-trained binary routing (`RouteLLM`, ICLR 2025):**
   - Formulates routing as a win-probability estimator `P_theta(win_strong | q)` trained on Chatbot Arena human preference data plus data augmentation, paired with a cost threshold `alpha in [0, 1]` that sends `P < alpha` to `M_weak` and `P >= alpha` to `M_strong`.
   - Unlike cascading approaches (`Frugal-GPT`, `AutoMix`) that invoke multiple models sequentially and add latency, a router invokes a **single model per query**.
   - Achieves **over 2× cost reduction** without sacrificing response quality across public benchmarks (MMLU, MT Bench, GSM8K) and generalizes to strong/weak pairs unseen during training.

2. **Step-level agent routing and SLM-default / LLM-fallback systems (SLM Survey §4.3):**
   - **Switchcraft:** Routes each tool call to the cheapest model likely to succeed, reaching 78.3% accuracy at 59% lower cost than the best single model (75.6%).
   - **AgentRouter:** Routes individual steps of agent trajectories across four model tiers, reporting a **72% cost reduction** while retaining **97.3%** of frontier-only quality (finding frontier-only agents spend 60–80% of budget on steps smaller models handle equally well).
   - **SATER** trains SLMs with confidence-aware rejection for both routing and cascades; **Arch-Router** (1.5B) maps queries to user-defined domain/action preferences.

3. **System-1 decision models and calibration/bias caveats (SLM Survey §4.4):**
   - **AnyS1** compiles >1,000 skills into a calibrated 4B System-1 model with fallback to a larger model, cutting episode cost by **75–91%** and model-call time by **63–92%**.
   - **JEV-as-a-Judge** escalates uncertain pairs to a frontier judge, matching or beating the frontier judge at 41% of its fee.
   - **Empirical failure modes:** Zero-shot System-1 routers failed to beat chance on agent-harness decision points in one audit (`slm-survey-2501-05465.txt` §4.4); small System-1 models rarely succeed in closed-loop environments (`System1-Arena`); and typed decision models exhibit position-swap and CALM bias on 3–8 of 12 tests despite good calibration.

## Evidence Boundary
- Routing savings depend heavily on query difficulty distribution and router calibration; long-horizon open-ended planning remains the weakest domain for SLM-default routing (`slm-survey-2501-05465.txt` §4.3).
