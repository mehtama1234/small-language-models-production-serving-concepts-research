# Heterogeneous Routing and Cascades (RouteLLM)

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** sorter, threshold, cheap, expert, mismatch

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a fast front-desk sorter decide before answering whether a cheap helper will match an expensive expert, and when does that sorter backfire?

A trained sorter scores each incoming question before any answer is written and compares that score against a cost threshold. Simple questions go to the cheap helper and hard ones go to the expert, cutting costs while keeping most of the expert's quality. When live questions mismatch the sorter's training examples, however, it sends hard questions to the cheap helper and performs worse than a coin flip.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** Learn a pre-generation binary win-prediction router from human preference battles augmented with small in-domain golden or judge-labeled examples, then apply a tunable probability threshold alpha to send each query to either a weak or strong model in a single inference call.
2. **Why it helps:** Invoking only one model per query avoids the extra waiting time of sequential cascades or multi-model ensembles, while learning query-level win probabilities sends easy prompts to models that cost up to 50 to 100 times less per token.
3. **Why that matters:** It directly targets the proxy gap between a cheap pre-generation difficulty score and true answer quality, showing that routing saves over 2x to 3.66x only when the router's preference training set actually overlaps the target query distribution.
4. **Simple picture:** An emergency room triage nurse glances at each patient's intake sheet to send sprains to a quick clinic and chest pain to a specialist—saving hours unless a new illness arrives with unfamiliar symptoms that fool the nurse.
5. **What would disprove it:** Sweep the cost threshold alpha on a held-out, decontaminated benchmark and compute Average Performance Gap Recovered (APGR) against a random router (0.50); if APGR falls at or below 0.50—as RouteLLM observed on unaugmented GSM8K (0.438-0.475)—the router is failing to beat chance.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A customer support dispatcher who reads the first line of a ticket and assigns routine password resets to junior agents while sending billing disputes to senior specialists based on a strict cutoff score.
- **Where the analogy breaks:** A human dispatcher can ask a quick clarifying question before assigning a ticket, whereas a pre-generation router commits to one model from the prompt text alone without seeing a draft answer.
- **Boundary / counterexample:** Pre-generation routers trained only on general chat preferences degrade to random or worse-than-random on out-of-distribution domains (such as math or academic multiple-choice) until augmented with in-domain examples, and no single router architecture wins across every benchmark.
- **Transfer puzzle:** A fintech support team deploys an off-the-shelf chat router trained on public consumer conversations to split queries between a small open model and a frontier model for tax-compliance questions. After launch, their cost drops 50% but customer error rates jump higher than simply picking models at random. *Explain why the router performed worse than random and state the minimal data intervention required to fix it without replacing the serving stack.*
  - *Strong answer:* Identifies distribution mismatch between public chat preference data and specialized tax queries (causing miscalibrated win probabilities), and prescribes augmenting the router with a small in-domain set (roughly 1k-2k golden or judge-labeled tax pairs) and re-measuring APGR against random.
  - *Common misconception:* Concludes that the small model is useless for tax support or that a bigger router model alone will fix out-of-distribution routing without in-domain preference labels.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Win Prediction Model P_theta(win_s | q)** (the lightweight sorter that estimates how likely the expert is to beat the cheap helper on a given prompt), **Performance Gap Recovered (PGR) & APGR** (how much of the quality gap between the cheap helper and expert is kept across cost budgets (0.50 equals random routing)), **Call-Performance Threshold (CPT)** (the minimum share of expert calls needed to reach a target quality level), **Benchmark-Dataset Similarity S(B, D_pref)** (a score measuring how closely live queries match the sorter's training examples)
- **Source:** `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt` (SHA-256: `fb43c19b4091b3e3…`)
- **What proof does not establish:** Evaluations are limited to binary strong/weak routing on short single-turn prompts (average 95 input and 264 output tokens) across three benchmarks (MT Bench, MMLU, GSM8K); multi-turn agent trajectories, N-way routing across many models, and online distribution drift are not proven.
