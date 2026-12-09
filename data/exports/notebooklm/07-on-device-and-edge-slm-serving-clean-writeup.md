# On-Device and Edge SLM Serving — Clean Companion Writeup

> **Domain:** `small-language-models-production-serving-concepts-research` · **Fundamental Limit:** `boundary_constraint` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why does a small language model that looks tiny on paper still run out of memory or slow to a crawl after two turns on a smartphone?

Running a model directly on a phone or laptop hits three hard physical walls: total memory, memory bandwidth, and chip heat. Lowering weight precision and shrinking conversation history lets the model fit under the memory ceiling and stream faster. Even then, heat buildup forces phones to slow down sharply within just a couple of back-and-forth turns.

## 2. 5-Rung Why-Ladder
1. **What changed:** Co-design on-device small models with 4-bit or lower-bit weight quantization (such as AWQ, MXFP4, or ternary weights), hybrid state-space or convolution layers that shrink attention cache growth, and hardware-aware runtimes instead of porting full-precision all-attention transformers.
2. **Why it helps:** Packing each weight into 4 bits cuts memory footprint and per-token memory reads by roughly 4 times, while replacing most full-attention layers with state-space or short-convolution layers prevents the conversation cache from ballooning at long context lengths.
3. **Why that matters:** It directly respects the hard physical boundary constraints of consumer devices—fixed 8 to 24 GB RAM ceilings, finite memory bandwidth per generated token, and strict thermal envelopes that throttle sustained mobile speed by nearly half within two iterations.
4. **Simple picture:** Cooking a multi-course meal in a tiny camper van kitchen: even if you shrink the ingredients to fit the mini-fridge, the narrow counter limits how fast you can plate dishes, and the small stove overheats if you run it nonstop.
5. **What would disprove it:** Measure sustained tokens per second, peak RAM, and energy across ten consecutive long-context turns on a target smartphone or 8 GB edge board; if throughput drops by 50% due to thermal throttling or memory overflows before target context length, cold-start benchmark claims do not hold in deployment.

## 3. Analogy & Where It Breaks
- **Familiar example:** Streaming high-definition video on a phone over a metered cellular plan while the phone sits in direct sunlight: storage, pipe speed, and heat each impose a separate hard stop.
- **Where it breaks:** Video streaming can drop resolution smoothly when the network slows, whereas exceeding device RAM crashes the language model outright and aggressive sub-4-bit compression causes abrupt reasoning errors.

## 4. Active-Recall Transfer Check
- **Scenario:** An automotive team wants to run a 20B sparse mixture-of-experts model (3B active parameters per token) in 16-bit precision inside a car dashboard module that has 12 GB of total RAM available for AI.
- **Question:** *Predict whether the model will boot and run, explain which boundary constraint stops it despite having only 3B active parameters, and name two architectural or precision changes that could make it fit.*
- **Strong answer:** Predicts an immediate out-of-memory failure because all 20B total weights (~40 GB in 16-bit) must be stored even though only 3B activate per token, and names 4-bit weight quantization (MXFP4/INT4, ~10 GB) plus on-demand flash streaming or switching to a smaller dense/hybrid model with bounded KV cache.
- **Common misconception:** Assumes that because only 3B parameters are active per token, the model only needs ~6 GB of RAM in 16-bit precision and will easily fit inside 12 GB.
