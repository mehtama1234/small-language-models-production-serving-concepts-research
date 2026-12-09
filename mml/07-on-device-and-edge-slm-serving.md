# On-Device and Edge SLM Serving

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** memory, bandwidth, heat, precision, ceiling

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does a small language model that looks tiny on paper still run out of memory or slow to a crawl after two turns on a smartphone?

Running a model directly on a phone or laptop hits three hard physical walls: total memory, memory bandwidth, and chip heat. Lowering weight precision and shrinking conversation history lets the model fit under the memory ceiling and stream faster. Even then, heat buildup forces phones to slow down sharply within just a couple of back-and-forth turns.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** Co-design on-device small models with 4-bit or lower-bit weight quantization (such as AWQ, MXFP4, or ternary weights), hybrid state-space or convolution layers that shrink attention cache growth, and hardware-aware runtimes instead of porting full-precision all-attention transformers.
2. **Why it helps:** Packing each weight into 4 bits cuts memory footprint and per-token memory reads by roughly 4 times, while replacing most full-attention layers with state-space or short-convolution layers prevents the conversation cache from ballooning at long context lengths.
3. **Why that matters:** It directly respects the hard physical boundary constraints of consumer devices—fixed 8 to 24 GB RAM ceilings, finite memory bandwidth per generated token, and strict thermal envelopes that throttle sustained mobile speed by nearly half within two iterations.
4. **Simple picture:** Cooking a multi-course meal in a tiny camper van kitchen: even if you shrink the ingredients to fit the mini-fridge, the narrow counter limits how fast you can plate dishes, and the small stove overheats if you run it nonstop.
5. **What would disprove it:** Measure sustained tokens per second, peak RAM, and energy across ten consecutive long-context turns on a target smartphone or 8 GB edge board; if throughput drops by 50% due to thermal throttling or memory overflows before target context length, cold-start benchmark claims do not hold in deployment.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Streaming high-definition video on a phone over a metered cellular plan while the phone sits in direct sunlight: storage, pipe speed, and heat each impose a separate hard stop.
- **Where the analogy breaks:** Video streaming can drop resolution smoothly when the network slows, whereas exceeding device RAM crashes the language model outright and aggressive sub-4-bit compression causes abrupt reasoning errors.
- **Boundary / counterexample:** Sub-4-bit quantization degrades reasoning accuracy sharply on smaller models, sparse mixture-of-experts models still hit RAM ceilings via total stored weights unless streamed from flash, and mobile NPU offloading can increase energy use by up to 51% while trailing CPUs in prefill.
- **Transfer puzzle:** An automotive team wants to run a 20B sparse mixture-of-experts model (3B active parameters per token) in 16-bit precision inside a car dashboard module that has 12 GB of total RAM available for AI. *Predict whether the model will boot and run, explain which boundary constraint stops it despite having only 3B active parameters, and name two architectural or precision changes that could make it fit.*
  - *Strong answer:* Predicts an immediate out-of-memory failure because all 20B total weights (~40 GB in 16-bit) must be stored even though only 3B activate per token, and names 4-bit weight quantization (MXFP4/INT4, ~10 GB) plus on-demand flash streaming or switching to a smaller dense/hybrid model with bounded KV cache.
  - *Common misconception:* Assumes that because only 3B parameters are active per token, the model only needs ~6 GB of RAM in 16-bit precision and will easily fit inside 12 GB.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Activation-Aware Weight Quantization (AWQ)** (4-bit weight compression that protects the top 0.1%-1% salient channels using activation magnitudes), **KV-Cache Memory Footprint** (the growing workspace memory needed to store prior conversation tokens during generation), **Hybrid SSM / Gated DeltaNet Architecture** (replacing most full-attention layers with fixed-state layers so 64K-token context fits in ~1.55 GiB instead of ~7.50 GiB), **Thermal Throttling** (chip heat buildup forcing a smartphone to lose nearly half its sustained token speed within two iterations)
- **Source:** `raw-material/auto-ingested/slm-survey-2501-05465.txt` (SHA-256: `96300574940a7792…`)
- **What proof does not establish:** Hardware measurements cited in Section 4.5 (iPhone 16 Pro throttling, NPU vs. CPU prefill/decode ratios, and 10x framework gaps) are reported from individual empirical studies on specific chips and models (such as 4-bit Qwen2.5-1.5B) rather than a uniform controlled benchmark across all edge devices.
