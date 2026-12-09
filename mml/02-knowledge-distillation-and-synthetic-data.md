# Knowledge Distillation & Synthetic Data

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** steps, drafts, filter, teacher, facts

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** How can a smaller student model beat its own larger teacher on hard math and science problems?

Raw web pages hide the middle steps of reasoning, making left-to-right learning noisy for a small model. By rewriting real problems into clear step-by-step drafts and using a strict filter to keep only verified solutions, a student learns denser signal than one teacher reply holds. This advantage flips on broad trivia because small models still lack space to memorize rare facts.

## 5-Rung Why-Ladder (Fundamental Limit: `information`)
1. **What changed:** Phi-4 and modern distillation pipelines replace raw web pretraining and single-pass teacher imitation with curated organic seeds, plurality difficulty filtering, self-revision loops, instruction reversal, execution-checked synthetic traces, and on-policy student rollout feedback.
2. **Why it helps:** Each synthetic token explicitly reveals the causal reasoning step conditioned on prior tokens and removes ambiguous or wrong answers before training, increasing usable teaching information per token while matching inference-time prompt formats.
3. **Why that matters:** Limited model capacity and training compute can spend every gradient update on high-signal reasoning chains instead of absorbing unedited web noise, directly loosening the information bottleneck per training token.
4. **Simple picture:** A student studying a workbook where every problem is checked by tests and rewritten into clear steps can outscore the professor who scribbled messy notes on a chalkboard.
5. **What would disprove it:** Train two identical 14B models on the same token count—one on unfiltered teacher outputs and one on plurality-filtered, execution-verified, self-revised synthetic traces from organic seeds; if held-out fresh competition math (e.g., post-cutoff AMC) shows no gain, the explanation is false.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A chess player studying 1,000 annotated grandmaster games with computer-checked variations improves faster than one watching 10,000 unannotated blitz games.
- **Where the analogy breaks:** A chess engine verifies every move with exact rules, whereas open-ended text synthesis lacks an exact checker outside code and math, allowing teacher errors or style biases to leak in.
- **Boundary / counterexample:** Synthetic reasoning data does not cure parametric memorization limits (Phi-4 scores 3.0 on SimpleQA vs GPT-4o's 39.4), and sub-3B students suffer a learnability gap on overly long teacher chains of thought.
- **Transfer puzzle:** A biotech team wants to train a 3B SQL-and-assay assistant using traces from a 70B reasoning model, and plans to drop all real user queries in favor of 100% model-generated questions. *Predict two failure modes in their plan and name the two guards needed to fix them.*
  - *Strong answer:* Predicts diversity collapse from dropping organic seed queries and a small-model learnability gap on long 70B reasoning traces; guards with curated real query seeds, execution/plurality verification, and mixed-length or on-policy distillation.
  - *Common misconception:* Assumes a stronger 70B teacher and 100% synthetic questions automatically produce the best possible 3B student.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Plurality-Filtered Rejection Sampling** (using majority agreement across independent drafts as a filter to keep medium-difficulty verified problems), **Instruction Reversal** (generating problem prompts from existing code and keeping pairs that faithfully regenerate the code), **On-Policy Distillation** (scoring the student's own generated drafts with teacher feedback so training matches inference), **Small-Model Learnability Gap** (the point where a very small student cannot absorb long teacher reasoning steps without mixed shorter traces)
- **Source:** `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt` (SHA-256: `acf6eae02a56f9ce…`)
- **What proof does not establish:** Phi-4's STEM gains do not prove that synthetic data can replace organic seed diversity or expand long-tail factual memorization without retrieval.
