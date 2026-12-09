# Frontier Source 04: Production 4-Bit Formats — AWQ INT4, MXFP4, and NVFP4

- **Provenance / Local Primary Anchors:**
  - `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` (SHA-256: `1caf3363986e0594f8e4e063a98f94b0d705064b4d3916492923fde80cfa855e`, §1, §3.1, §3.2)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, §3.5.1, §4.5)
- **Inspection Scope:** `selected_sections_read`
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)

## Key Verified Findings

1. **Production adoption of AWQ W4A16 across serving engines (AWQ §1):**
   - AWQ's calibration-light per-channel scaling (`s = s_X^alpha`, grid-searched over `alpha in [0, 1]` without backpropagation or second-order reconstruction) avoids overfitting to calibration sets and preserves instruction-tuned and multimodal generalization.
   - Verified production integrations listed in AWQ §1 include HuggingFace Transformers, NVIDIA TensorRT-LLM, Microsoft DirectML, Google Vertex AI, Intel Neural Compressor, Amazon SageMaker, AMD, FastChat, vLLM, and LMDeploy.

2. **Mathematical mechanism of AWQ salient-channel protection (AWQ §3.2, Eq. 1–5):**
   - Uniform group quantization has error `Err(Q(w)x) = Delta * RoundErr(w/Delta) * x`.
   - Scaling salient weight channel `w` by `s > 1` and inversely scaling input `x` by `1/s` (fused into the preceding layer) yields relative error ratio `(Delta' / Delta) * (1/s)`.
   - When `s` is moderate (e.g., `s = 2` on OPT-6.7B, AWQ Table 2), only 8.2% of groups change their max-scaler `Delta`, average `Delta'/Delta = 1.038`, and salient-channel error drops to `0.519×`, cutting WikiText-2 PPL from 23.54 to 11.92. Pushing `s = 4` changes `Delta` in 21.2% of groups (`Delta'/Delta = 1.213`), degrading non-salient channels and raising PPL back to 12.36.

3. **Transition from post-training INT4 to native 4-bit floating-point (MXFP4 / NVFP4) in 2025–2026 (SLM Survey §3.5.1, §4.5):**
   - Four-bit floating-point formats have moved from post-training compression into native release and training recipes:
     - **gpt-oss-20b** ships its MoE weights in **MXFP4** so the 20B-total / small-active model fits inside 16 GB of accelerator memory.
     - **Inkling 2 Mini** (26.4B total, 3.4B active) trains and serves most of its expert weights in **NVFP4**, yielding an approximately 20 GB footprint.
   - Consequently, the practical on-device/single-GPU boundary is increasingly set by **memory footprint** (16–24 GB) rather than raw parameter count.

## Evidence Boundary
- Specific TorchAO and vLLM LLM Compressor API flags are external to the local `.txt` corpus; this note pins only the verified AWQ, W8A8/W4A16, MXFP4, and NVFP4 algorithmic and memory-footprint evidence present in the local corpus.
