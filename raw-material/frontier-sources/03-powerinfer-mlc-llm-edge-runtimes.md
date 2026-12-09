# Frontier Source 03: Edge Runtimes — TinyChat, MLC-LLM, Flash-Offloaded MoE, and Mobile Thermal Limits

- **Provenance / Local Primary Anchors:**
  - `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt` (SHA-256: `1caf3363986e0594f8e4e063a98f94b0d705064b4d3916492923fde80cfa855e`, §1, §2, §4)
  - `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792b73b4d9115dfa4d752a84ba73a3f22edcf788fdf22c322d3`, §3.3.2, §4.5)
  - `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt` (SHA-256: `b402a1964717b246b462671a85e3f70a771a438b0cf2813cf13467447ef5f130`, §3.2)
- **Inspection Scope:** `selected_sections_read`
- **Review Status:** `draft_awaiting_meaning_review` (`claims_allowed: false`)

## Key Verified Findings

1. **Closing the gap between theoretical bit-savings and measured edge speed (AWQ §1, §2, §4):**
   - Reducing weights to 4 bits does not automatically yield a 4× speedup on byte-aligned hardware because of intermediate DRAM traffic, dequantization cost, and kernel launch overhead.
   - **TinyChat** combines on-the-fly dequantization, platform-aware 4-bit weight packing, and kernel fusion to reach a **3.2–3.3× average speedup** over HuggingFace FP16 across desktop, laptop, and mobile GPUs—delivering 30 tokens/second for a 13B model on an 8 GB laptop RTX 4070 and fitting Llama-2-70B onto a 64 GB Jetson Orin (and smaller 4-bit models onto an 8 GB / 15 W Jetson Orin Nano).
   - **MLC-LLM** (cited in AWQ §2) compiles quantized SLMs across heterogeneous edge CPUs and GPUs using a TVM backend.
   - **ChatRTX** (cited in NVIDIA SLM §3.2) demonstrates offline local execution of SLMs on consumer GPUs with low latency and local data control.

2. **Storage-aware sparse & on-device architectures (SLM Survey §3.3.2, §4.5):**
   - **SmallThinker-4B-A0.6B** designs MoE for local storage from scratch, using a pre-attention router that prefetches needed experts from storage while attention computes, paired with NoPE/RoPE hybrid sparse attention to cut KV-cache memory.
   - **Apple Foundation Models** (2025 ~3B with KV-cache sharing and 2-bit QAT; 2026 adds a sparse 20B model loading experts from flash storage on demand) and **MobileLLM-Flash** (350M–1.4B via hardware-in-the-loop architecture search that runs on standard runtimes without custom kernels) illustrate hardware-co-designed edge SLMs.

3. **Empirical hardware bottlenecks: thermals, NPU prefill/decode asymmetry, and framework gaps (SLM Survey §4.5):**
   - Benchmarking 4-bit Qwen2.5-1.5B across a Raspberry Pi 5 with NPU, two flagship smartphones, and a laptop GPU reveals that **thermal throttling** is the binding constraint on phones: the iPhone 16 Pro loses nearly half its throughput within two iterations.
   - Stage-level mobile profiling shows CPUs outperform NPUs in prefill by up to **1.6×**, NPUs deliver only **1.05–1.2×** speedup in decode, and heavier NPU offloading can raise energy consumption by up to **51%**.
   - Cross-framework studies attribute up to **10× efficiency gaps** on NPUs to inference framework implementation rather than silicon limits.

## Evidence Boundary
- PowerInfer's sparse-neuron CPU/GPU split is a well-known runtime in the same edge-inference category, though it is not directly benchmarked in the local `.txt` corpus; all quantitative claims above are strictly pinned to TinyChat, MLC-LLM, SmallThinker, and the §4.5 measurement studies verified locally.
