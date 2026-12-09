# Frontier Source 01: Gemma 4, Ministral 3, and Granite 4.2 SLM Architecture Landscape

- **Provenance / Local Primary Anchor:** `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, Fall 2026 edition 2026.4, arXiv:2501.05465v3)
- **Secondary Local Anchor:** `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (SHA-256: `b402a1964717b246b462671a85e3f70a771a438b0cf2813cf13467447ef5f130`, arXiv:2506.02153v3)
- **Inspection Scope:** `selected_sections_read` (Table 2, Figure 3, §2.1.3, §2.1.6, §2.1.8)
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)

## Key Verified Findings

1. **Shift from uniform dense transformers to hybrid and small-active MoE layouts:**
   - As documented in `slm-survey-2501-05465.txt` (Table 2 and Figure 3), 7 of 13 task-agnostic SLMs released in 2025–2026 interleave different layer types (local/global attention, linear attention / Gated DeltaNet, short convolutions, or Mamba-2), and hybrid/small-active MoE designs account for 15 of 28 releases from mid-2025 onward (including 8 of 14 releases in 2026).
   - Native contexts of 128K–262K tokens and vocabularies above 128K tokens have become standard across modern SLMs.

2. **Google Gemma 3 / 3n / 4 lineage (§2.1.6, Table 2):**
   - **Gemma 3 (1B–27B):** Trained with distillation, raises the local-to-global attention ratio (5 local : 1 global for Gemma 3 4B, window 1024, context 131,072, vocab 262,208) to cut KV-cache memory.
   - **Gemma 3n:** Uses a MatFormer nested design (E2B nested inside E4B) with per-layer embedding caching so 5B/8B raw-parameter models run with 2B/4B memory footprints (as low as 2 GB for E2B and 3 GB for E4B, §4.5).
   - **Gemma 4:** Ships E2B (2.3B effective parameters) and E4B (4.5B effective parameters; Table 2: 42 layers, dim 2560, 35 local + 7 global attention layers, window 512, 128K context, 262,144 vocab) accepting text, image, and audio, alongside a 26B MoE model with 4B active parameters and a 31B dense model. Gemma 4 12B (June 2026, 11.95B dense, 256K context) trails Gemma 4 26B A4B on every reported benchmark except Tau2.

3. **Mistral Ministral 3 lineage (§2.1.3, Table 2):**
   - **Ministral 3 (3B, 8B, 14B, Apache 2.0):** Replaces earlier Ministral models with base, instruct, and reasoning variants obtained via **Cascade Distillation** (iteratively pruning and distilling Mistral Small 3.1) rather than training each size from scratch.
   - Table 2 configuration for **Ministral 3 8B**: `dim=4096`, `layers=34`, `head_dim=128`, `FFN=14336`, `heads=32`, `kv_heads=8`, `context=262144`, `vocab=131072`, uniform attention, with image understanding support.

4. **IBM Granite 4.0 and 4.2 lineage (§2.1.8, Table 2):**
   - **Granite 4.0:** Moves most of the family to a hybrid layout (4 attention layers + 36 Mamba-2 layers), including H-Micro (3B dense, 67.43 MMLU, 84.32 IFEval), H-Tiny (7B total, 1B active via 64 experts), and H-1B Nano, while maintaining dense transformer variants (Granite 4.0 Micro: `dim=2560`, `layers=40`, `heads=40`, `kv_heads=8`, `context=131072`) for runtimes lacking Mamba-2 kernels.
   - **Granite 4.2 (August 2026):** Adds dense 3B, 8B, and 30B models with native switchable reasoning.

5. **Complementary 2025–2026 Hybrid & Overtrained SLMs (Table 2, §2.1.1, §2.1.7, §3.5.2):**
   - **Qwen3 (0.6B–14B):** Trained on 36T tokens (double Qwen2.5's 18T) across 119 languages with hybrid thinking modes. **Qwen3.5-9B** moves to 24 Gated DeltaNet + 8 attention layers with 262K native context and 248K vocab.
   - **Nemotron Nano 2 (9B):** Pretrained as a 12B Mamba-Transformer on 20T tokens in FP8 and pruned-and-distilled to 9B (27 Mamba-2 + 4 attention + 25 MLP layers), fitting 128K-token inference on a single A10G GPU.
   - **SmolLM3-3B:** Pretrained on 11.2T tokens with no positional encoding (NoPE) in every 4th layer and dual think/no-think modes.

## Evidence Boundary
- Model card figures (e.g., Qwen3.5-9B, Gemma 4 effective parameters) are vendor-reported as noted in `slm-survey-2501-05465.txt` §1.1 and §2.1.1 and have not been independently reproduced here.
