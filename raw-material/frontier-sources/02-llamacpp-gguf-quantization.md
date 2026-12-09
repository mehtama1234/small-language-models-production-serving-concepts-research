# Frontier Source 02: llama.cpp, GGUF, and Group-Wise Low-Bit Weight Quantization

- **Provenance / Local Primary Anchors:**
  - `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` (SHA-256: `1caf3363986e0594f8e4e063a98f94b0d705064b4d3916492923fde80cfa855e`, MLSys 2024 Best Paper, arXiv:2306.00978v6)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, Fall 2026 edition 2026.4, §3.5.1, §4.5)
- **Inspection Scope:** `selected_sections_read` (AWQ §1–4; SLM Survey §3.5.1, §4.5)
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)

## Key Verified Findings

1. **Why weight-only low-bit quantization dominates local SLM decoding (AWQ Figure 3, §2):**
   - On an NVIDIA RTX 4090 running Llama-2-7B, the generation (decode) stage takes 310 ms for 20 tokens versus 10 ms for a 200-token context (prefill) stage.
   - Decode arithmetic intensity is approximately 1 FLOP/Byte in W16A16 (memory-bandwidth bound), whereas W4A16 raises arithmetic intensity by 4× (to 4 FLOPs/Byte).
   - Weight memory access is 79× larger than activation access in attention layers (134 MB vs 1.7 MB) and 1700× larger in FFN layers (271 MB vs 0.2 MB), making weight-only compression the primary lever for decode throughput.

2. **Group-wise INT4 / INT3 formats and `llama.cpp` ecosystem (AWQ §2, §3.2):**
   - `llama.cpp`, `exllama`, and `FlexGen` use group-wise INT4 quantization (e.g., group size 128) to shrink weight I/O and enable consumer CPU/GPU deployment without server-class HBM.
   - Plain round-to-nearest (RTN) group quantization suffers severe perplexity collapse at 3 bits (e.g., OPT-6.7B WikiText-2 PPL rises from 10.86 in FP16 to 23.54 in INT3-g128 RTN; OPT-1.3B rises from 14.62 to 119.00, AWQ Table 1).
   - Protecting just 0.1%–1% of salient weight channels selected by **activation magnitude** (not weight magnitude) collapses the error gap (OPT-6.7B PPL drops from 23.54 to 11.39; AWQ per-channel scaling achieves 11.39 without mixed-precision hardware overhead, AWQ Table 3).

3. **Sub-4-bit and reasoning-model sensitivity boundaries (SLM Survey §3.5.1):**
   - Native ternary / 1.58-bit training (`BitNet b1.58 2B4T`, 2B params on 4T tokens) and `BitNet Distillation` (up to 10× memory savings and 2.65× faster CPU inference) plus `ParetoQ` (learning transition between 2 and 3 bits) push below 4 bits.
   - `EdgeRazor` combines mixed-precision quantization with layer-adaptive distillation, reducing a 1.58-bit Qwen3-0.6B from 1.11 GB to 0.19 GB with 15.16× faster decoding.
   - **Critical caveat for reasoning SLMs:** A systematic study of weight, KV-cache, and activation quantization on 1.5B–70B reasoning models (`slm-survey-2501-05465.txt` §3.5.1) finds W8A8 and W4A16 near-lossless, whereas sub-4-bit widths carry significant accuracy risk that is largest for smaller models and harder tasks.

## Evidence Boundary
- Specific GGUF file-format header specifications are not inside the local `.txt` corpus; this note pins only the group-wise quantization principles, `llama.cpp` citation, and empirical perplexity/accuracy boundaries verified in `awq-activation-aware-quantization-2306-00978.txt` and `slm-survey-2501-05465.txt`.
