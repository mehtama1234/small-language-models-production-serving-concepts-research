# Small Language Models & Production Serving (Signal-Desk OS Research Desk)

> **Epistemic Status:** `review_status: "draft_awaiting_meaning_review"` · `claims_allowed: false`  
> Every research survey, 5-Rung Why-Ladder + 3-Layer MML brief, evidence ledger entry, and deterministic Zero-GPU verification lab is grounded in SHA-256 pinned primary arXiv papers and verified frontier systems sources.

---

## Repository Highlights

- **Primary arXiv Sources (`raw-material/auto-ingested/`):** **7 SHA-256 pinned primary files** —
  1. `slm-survey-2501-05465.txt` — *Small Language Models (SLMs) Can Still Pack a Punch: A Living Survey* (Fall 2026 edition 2026.4, `arXiv:2501.05465v3`)
  2. `phi4-technical-report-2412-08905.txt` — *Phi-4 Technical Report* (Microsoft Research, `arXiv:2412.08905`)
  3. `awq-activation-aware-quantization-2306-00978.txt` — *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration* (MLSys 2024 Best Paper, `arXiv:2306.00978v6`)
  4. `eagle3-speculative-decoding-2503-01840.txt` — *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test* (`arXiv:2503.01840`)
  5. `nvidia-slm-agentic-ai-2506-02153.txt` — *Small Language Models are the Future of Agentic AI* (NVIDIA Research full text, `arXiv:2506.02153v3`)
  6. `https-arxiv-org-abs-2506-02153.txt` — Official arXiv abstract & v3 revision record for `arXiv:2506.02153`
  7. `routellm-cascade-routing-2406-18665.txt` — *RouteLLM: Learning to Route LLMs with Preference Data* (ICLR 2025, `arXiv:2406.18665v4`)
- **Frontier Scan (`raw-material/frontier-sources/`):** **6 SHA-256 pinned frontier sources** covering Gemma 4 / Ministral 3 / Granite 4.2 architectures, `llama.cpp` / GGUF & 1.58-bit quantization, edge runtimes (TinyChat / MLC-LLM / flash-offloaded MoE / mobile thermals), production 4-bit formats (AWQ INT4 / MXFP4 / NVFP4), SLM+LLM routing & System-1 decision models, and enterprise SLM unit economics.
- **Evidence Findings Ledger (`papers/`):** [`papers/findings-ledger.json`](papers/findings-ledger.json) (13 SHA-256 disk-verified entries across `academia`, `industrial_lab`, and `industry`) + [`papers/CATALOG.md`](papers/CATALOG.md).
- **3-Lens Survey:** [`analysis/survey/themes-and-3-lens-survey.md`](analysis/survey/themes-and-3-lens-survey.md) (Academia, Industrial Lab, Industry Production Reality, and Gap Diagnosis across all 8 pillars).
- **8 Deep Surveys (`research/deep-surveys/`):** Evidence-pinned technical deep dives citing only verified local files.
- **8 Validated 5-Rung Why-Ladder + 3-Layer MML Briefs (`mml/`):** All 8 pass `why_ladder.py validate` (`exit 0`, everyday words first, explicit analogy breakpoints, transfer puzzles + rubrics, `claims_allowed: false`).
- **8 Deterministic Zero-GPU Verification Labs (`labs/`):** Pure Python stdlib simulations reproducing every core mechanism (`python3 labs/run_all_labs.py` → `data/exports/lab-verification-results.json`).
- **24 NotebookLM Podcast Kit Files (`data/exports/notebooklm/`):** 3 files per topic (`*-notebooklm-source.md`, `*-clean-writeup.md`, `*-podcast-prompt.txt`) + `INDEX.md`.
- **Interactive Signal Desk Studio (`site/`):** [`site/index.html`](site/index.html) (editorial reader + ⌘K search + 13-entry filterable ledger + **SLM+LLM Routing & $/M-Token Unit Economics Live Toy** with SVG `FalsifierGauge`) and [`site/learn.html`](site/learn.html) (Active Learning Transfer-Puzzle Practice Deck + SVG Mastery Ring).

---

## 8 Thematic Pillars & Verified Lab Results

| # | Theme Slug | Fundamental Limit | Deep Survey & MML Brief | Zero-GPU Lab Highlight (`data/exports/lab-verification-results.json`) |
|---|---|---|---|---|
| 1 | `01-slm-architecture-and-data-efficiency` | `sample_support` | [Survey](research/deep-surveys/01-slm-architecture-and-data-efficiency.md) · [MML](mml/01-slm-architecture-and-data-efficiency.md) | At 128K context, hybrid layouts cut KV-cache memory **4.81×–8.47×** vs. uniform GQA (`17.00 GB` → `3.53 GB` Gemma 4 E4B, `2.01 GB` Nemotron Nano 9B v2; uniform MHA `64.0 GB`) |
| 2 | `02-knowledge-distillation-and-synthetic-data` | `information` | [Survey](research/deep-surveys/02-knowledge-distillation-and-synthetic-data.md) · [MML](mml/02-knowledge-distillation-and-synthetic-data.md) | Plurality filtering (`3–4/5` agreement across 2,000 seeds) lifts synthetic accuracy **62.15% → 81.96% (+19.81 pp)** while concentrating **66.46%** of retained tokens on medium-difficulty seeds |
| 3 | `03-post-training-quantization-awq-fp4` | `information` | [Survey](research/deep-surveys/03-post-training-quantization-awq-fp4.md) · [MML](mml/03-post-training-quantization-awq-fp4.md) | Uniform INT3 AWQ scaling (`alpha=0.25`) cuts MSE **1.61×** (`4.6744 → 2.9115`) vs. weight-norm protection (`4.6224`); over-scaling (`s=6`) inflates `Delta` in **67.2%** of groups (`MSE 10.4239`) |
| 4 | `04-speculative-drafting-with-slms-eagle3` | `feedback_or_delay` | [Survey](research/deep-surveys/04-speculative-drafting-with-slms-eagle3.md) · [MML](mml/04-speculative-drafting-with-slms-eagle3.md) | EAGLE-3 scales accept length **3.31 → 4.17** (`3.23×` at `B=1`, `1.37×` over EAGLE-2, `1.41×` throughput at `B=64`); naive no-feature-loss stalls at `2.05` (`1.59×`); severe domain shift drops speedup to `0.91×` |
| 5 | `05-slms-for-agentic-ai-and-tool-use` | `incentive_or_proxy_gap` | [Survey](research/deep-surveys/05-slms-for-agentic-ai-and-tool-use.md) · [MML](mml/05-slms-for-agentic-ai-and-tool-use.md) | Heterogeneous SLM conversion cuts episode cost **54.0%** on MetaGPT (`2.04×` speedup, `300`-episode LoRA breakeven) and **63.0%** on Cradle (`2.47×` speedup, `257`-episode breakeven) |
| 6 | `06-heterogeneous-routing-and-cascades-routellm` | `incentive_or_proxy_gap` | [Survey](research/deep-surveys/06-heterogeneous-routing-and-cascades-routellm.md) · [MML](mml/06-heterogeneous-routing-and-cascades-routellm.md) | In-domain calibrated router hits **APGR `0.7692`** (`CPT50 = 22.5%`, **4.30×** cost saving); unaugmented OOD shift collapses APGR below random to **`0.4791`**; domain augmentation recovers **`0.6952`** |
| 7 | `07-on-device-and-edge-slm-serving` | `boundary_constraint` | [Survey](research/deep-surveys/07-on-device-and-edge-slm-serving.md) · [MML](mml/07-on-device-and-edge-slm-serving.md) | 8 GB phone throttles 3B hybrid INT4 from **28.9 → 15.0 tok/s** and cannot fit 7B INT4 at 4K ctx; 16 GB laptop fits 20B-A3B INT4 MoE (`43.0 tok/s`); 24 GB consumer GPU sustains **163.5 tok/s** on 7B INT4 |
| 8 | `08-production-slm-unit-economics-and-slos` | `waiting_or_movement` | [Survey](research/deep-surveys/08-production-slm-unit-economics-and-slos.md) · [MML](mml/08-production-slm-unit-economics-and-slos.md) | 1×GPU 8B SLM sustains **40.0 QPS** at **`$0.0181/M`** vs. 4×GPU 70B LLM's **5.0 QPS** at **`$0.5787/M`** (**31.97×** saturated advantage), but drops to `$3.6169/M` at `0.2 QPS` (breakeven **`0.723 QPS`** vs. `$1/M` API) |

---

## Reproducible Verification Commands

```bash
# 1. Validate all 8 MML + Why-Ladder packets (must exit 0)
for f in mml/*.json; do
  python3 ../frontier-signal-atlas/engine/why_ladder.py validate "$f"
done

# 2. Run all 8 deterministic Zero-GPU verification labs
python3 labs/run_all_labs.py

# 3. Compile Signal Desk Studio (site/index.html + site/learn.html)
python3 scripts/build_signal_desk_reader.py

# 4. Rebuild NotebookLM podcast kits
python3 ../frontier-signal-atlas/engine/build_repo_pack.py --target .
```

## Website

`site/index.html` is the course's start page, built from the signal-desk-ui kit: one page for each unit, a sources page with every number, its source and where in it, and the kit's own CSS, one script and fonts in `site/sd-kit/`. It makes
no network request. The older pages stay in `site/`; the start page lists `earlier-index.html` and the pages its menu links to under "Earlier notes".

To rebuild it, with a signal-desk-ui checkout beside this one (run `npm ci` there once):

```bash
scripts/build_site_from_kit.sh ../signal-desk-ui
```

Open `site/index.html` in a browser; the folder also works from any static host. `site/site.json` records the kit
commit and the export date.
