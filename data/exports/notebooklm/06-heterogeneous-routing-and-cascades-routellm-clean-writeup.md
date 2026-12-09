# Heterogeneous Routing and Cascades (RouteLLM) — Clean Companion Writeup

> **Domain:** `small-language-models-production-serving-concepts-research` · **Fundamental Limit:** `incentive_or_proxy_gap` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** How can a fast front-desk sorter decide before answering whether a cheap helper will match an expensive expert, and when does that sorter backfire?

A trained sorter scores each incoming question before any answer is written and compares that score against a cost threshold. Simple questions go to the cheap helper and hard ones go to the expert, cutting costs while keeping most of the expert's quality. When live questions mismatch the sorter's training examples, however, it sends hard questions to the cheap helper and performs worse than a coin flip.

## 2. 5-Rung Why-Ladder
1. **What changed:** Learn a pre-generation binary win-prediction router from human preference battles augmented with small in-domain golden or judge-labeled examples, then apply a tunable probability threshold alpha to send each query to either a weak or strong model in a single inference call.
2. **Why it helps:** Invoking only one model per query avoids the extra waiting time of sequential cascades or multi-model ensembles, while learning query-level win probabilities sends easy prompts to models that cost up to 50 to 100 times less per token.
3. **Why that matters:** It directly targets the proxy gap between a cheap pre-generation difficulty score and true answer quality, showing that routing saves over 2x to 3.66x only when the router's preference training set actually overlaps the target query distribution.
4. **Simple picture:** An emergency room triage nurse glances at each patient's intake sheet to send sprains to a quick clinic and chest pain to a specialist—saving hours unless a new illness arrives with unfamiliar symptoms that fool the nurse.
5. **What would disprove it:** Sweep the cost threshold alpha on a held-out, decontaminated benchmark and compute Average Performance Gap Recovered (APGR) against a random router (0.50); if APGR falls at or below 0.50—as RouteLLM observed on unaugmented GSM8K (0.438-0.475)—the router is failing to beat chance.

## 3. Analogy & Where It Breaks
- **Familiar example:** A customer support dispatcher who reads the first line of a ticket and assigns routine password resets to junior agents while sending billing disputes to senior specialists based on a strict cutoff score.
- **Where it breaks:** A human dispatcher can ask a quick clarifying question before assigning a ticket, whereas a pre-generation router commits to one model from the prompt text alone without seeing a draft answer.

## 4. Active-Recall Transfer Check
- **Scenario:** A fintech support team deploys an off-the-shelf chat router trained on public consumer conversations to split queries between a small open model and a frontier model for tax-compliance questions. After launch, their cost drops 50% but customer error rates jump higher than simply picking models at random.
- **Question:** *Explain why the router performed worse than random and state the minimal data intervention required to fix it without replacing the serving stack.*
- **Strong answer:** Identifies distribution mismatch between public chat preference data and specialized tax queries (causing miscalibrated win probabilities), and prescribes augmenting the router with a small in-domain set (roughly 1k-2k golden or judge-labeled tax pairs) and re-measuring APGR against random.
- **Common misconception:** Concludes that the small model is useless for tax support or that a bigger router model alone will fix out-of-distribution routing without in-domain preference labels.
