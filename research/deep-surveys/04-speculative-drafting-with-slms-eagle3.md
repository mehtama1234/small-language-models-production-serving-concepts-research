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
  - Step-level reasoning speculation (`SpecReason` 1.4–3.0×, `Speculative CoT` 48–66% latency reduction, `ConfSpec` up to 2.24×, `CoSpec` arbitration) extends drafting from tokens to reasoning steps.

## 4. Failure Modes & Evidence Boundaries
- **Acceptance-rate collapse under mismatch:** If draft-target alignment drops (out-of-domain prompts, high sampling temperature, or unaligned vocabularies without heterogeneous-vocab algorithms), expected accepted tokens per verify step falls toward 1, making draft compute pure overhead.
- **Compute-bound batch ceiling:** As batch size grows into the compute-bound regime, verifying wide static draft trees wastes FLOPs unless dynamic confidence-based tree pruning (`EAGLE-2`/`EAGLE-3`) caps verification width.
- **Dependent-drafter coupling:** `EAGLE-3` requires target-model hidden states (`l, m, h`) and a target-specific trained draft layer, unlike plug-and-play independent SLM drafters.
