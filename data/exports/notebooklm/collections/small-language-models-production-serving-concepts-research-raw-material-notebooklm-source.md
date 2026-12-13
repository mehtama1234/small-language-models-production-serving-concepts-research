# small-language-models-production-serving-concepts-research — Collection: raw-material

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-13`) | Files: 13

## Source: `raw-material/auto-ingested/awq-activation-aware-quantization-2306-00978.txt`

AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION FOR
ON-DEVICE LLM COMPRESSION AND ACCELERATION
Ji Lin * 1 Jiaming Tang * 1 2 Haotian Tang † 1 Shang Yang † 1 Wei-Ming Chen 3 Wei-Chen Wang 1
Guangxuan Xiao 1 Xingyu Dang 1 4 Chuang Gan 5 6 Song Han 1 3
https://github.com/mit-han-lab/llm-awq
ABSTRACT
Large language models (LLMs) have transformed numerous AI applications. On-device LLM is becoming increas-
ingly important: running LLMs locally on edge devices can reduce the cloud computing cost and protect users’
privacy. However, the astronomical model size and the limited hardware resource pose significant deployment
challenges. We propose Activation-aware Weight Quantization (AWQ), a hardware-friendly approach for LLM
low-bit weight-only quantization. AWQ finds that not all weights in an LLM are equally important. Protecting
only 1% salient weights can greatly reduce quantization error. To identify salient weight channels, we should
refer to the activation distribution, not weights. To avoid the hardware-inefficient mix-precision quantization,
we mathematically derive that scaling up the salient channels can reduce the quantization error. AWQ employs
an equivalent transformation to scale the salient weight channels to protect them. The scale is determined by
collecting the activation statistics offline. AWQ does not rely on any backpropagation or reconstruction, so
it generalizes to different domains and modalities without overfitting the calibration set. AWQ outperforms
existing work on various language modeling and domain-specific benchmarks (coding and math). Thanks to
better generalization, it achieves excellent quantization performance for instruction-tuned LMs and, for the first
time, multi-modal LMs. Alongside AWQ, we implement TinyChat, an efficient and flexible inference framework
tailored for 4-bit on-device LLM/VLMs. With kernel fusion and platform-aware weight packing, TinyChat offers
more than 3× speedup over the Huggingface FP16 implementation on both desktop and mobile GPUs. It also
democratizes the deployment of the 70B Llama-2 model on mobile GPUs.
1 INTRODUCTION
Deploying large language models (LLMs) directly on edge
devices is crucial. On-device usage eliminates delays caused
by sending data to a cloud server and enables LLMs to op-
erate offline, which is beneficial for real-time applications
like virtual assistants, chatbots, and autonomous vehicles.
The operational costs associated with maintaining and scal-
ing centralized cloud infrastructure can also be reduced.
On-device LLM also enhances data security by keeping
sensitive information local, reducing the chance of data
breaches. LLMs, grounded in transformer-based architec-
tures (Vaswani et al., 2017), have gathered significant atten-
tion for their impressive performance across diverse bench-
marks (Brown et al., 2020; Zhang et al., 2022; Touvron
*: Algorithm co-lead, †: system co-lead. 1MIT 2Shanghai Jiao
Tong University 3NVIDIA 4Tsinghua University 5MIT-IBM Wat-
son AI Lab 6UMass Amherst. Correspondence to: Song Han
<songhan@mit.edu>.
Proceedings of the 7 th MLSys Conference, Santa Clara, CA, USA,
2024. Best Paper Award. Copyright 2024 by the author(s).
Quantization Algorithm: AWQ
Inference System: TinyChat
TinyChat Computer 
(Jetson Orin Nano)
MacBook 
(Apple M1)
AI PC 
(CPU / GPU)
Raspberry Pi   
(ARM CPU)
AWQ
int4fp16
Figure 1. We introduce AWQ, a versatile weight quantization
method for LLM. To implement AWQ, we developed TinyChat
to deploy 4-bit quantized LLMs into various edge platforms,
achieving a 3-4× performance boost compared to FP16. No-
tably, we’ve also manufactured a TinyChat computer, powered
by TinyChat, which contains an NVIDIA Jetson Orin Nano with
only 8GB of memory and 15W power consumption. Demo:
https://youtu.be/z91a8DrfgEw.
et al., 2023a; Scao et al., 2022). However, the large model
size leads to the high serving costs. For example, GPT-3
has 175B parameters, which is 350GB in FP16, while the
latest B200 GPU only has 192GB memory, let alone edge
devices.
arXiv:2306.00978v6  [cs.CL]  25 Apr 2026

AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration
Low-bit weight quantization for LLMs can significantly re-
duce the memory footprint of on-device LLM inference but
is hard. Quantization-aware training (QAT) is not efficient
due to the high training cost, while post-training quantiza-
tion (PTQ) suffers from large accuracy degradation under
a low-bit setting. The closest work is GPTQ (Franta

## Source: `raw-material/auto-ingested/eagle3-speculative-decoding-2503-01840.txt`

EAGLE-3: Scaling up Inference Acceleration of Large Language
Models via Training-Time Test
Yuhui Li1,3, Fangyun Wei2, Chao Zhang1, Hongyang Zhang3,4
1Peking University 2Microsoft Research
3University of Waterloo 4Vector Institute
yuhui.li@stu.pku.edu.cn, fawe@microsoft.com
c.zhang@pku.edu.cn, hongyang.zhang@uwaterloo.ca
Abstract
The sequential nature of modern LLMs makes
them expensive and slow, and speculative sam-
pling has proven to be an effective solution to
this problem. Methods like EAGLE perform
autoregression at the feature level, reusing top-
layer features from the target model to achieve
better results than vanilla speculative sampling.
A growing trend in the LLM community is
scaling up training data to improve model in-
telligence without increasing inference costs.
However, we observe that scaling up data pro-
vides limited improvements for EAGLE. We
identify that this limitation arises from EA-
GLE’s feature prediction constraints. In this
paper, we introduce EAGLE-3, which aban-
dons feature prediction in favor of direct token
prediction and replaces reliance on top-layer
features with multi-layer feature fusion via a
technique named training-time test. These im-
provements significantly enhance performance
and enable the draft model to fully benefit from
scaling up training data. Our experiments in-
clude both chat models and reasoning mod-
els, evaluated on five tasks. The results show
that EAGLE-3 achieves a speedup ratio up
to 6.5x, with about 1.4x improvement over
EAGLE-2. In the SGLang framework, EAGLE-
3 achieves a 1.38x throughput improvement at
a batch size of 64. The code is available at
https://github.com/SafeAILab/EAGLE.
1 Introduction
Modern Large Language Models (LLMs) are being
applied to more domains, with their improved capa-
bilities driven by scaling model parameters—some
LLMs now exceed hundreds of billions of param-
eters. In autoregressive generation, each token
requires accessing all model parameters, making
LLM inference slow and costly.
Recently, test-time scaling up has gained sig-
nificant attention. Models like ChatGPT o1 and
1 2 4 8
3.2
3.4
3.6
3.8
4.0
4.2
4.4Speedup
EAGLE-2
EAGLE-3
1 2 4 8
Data scale
4.0
4.5
5.0
5.5
6.0Accept length
EAGLE-2
EAGLE-3
Figure 1: Scaling law evaluated on the MT-bench using
LLaMA-Instruct 3.1 8B as the target model, with the
x-axis representing the data scale relative to ShareGPT.
The new architectural designs in EAGLE-3 enable an
increasing scaling curve, which was never observed in
the previous works.
DeepSeek-R1 (Guo et al., 2025) engage in delib-
erate reasoning before responding, pushing the
boundaries of LLM capabilities at the cost of longer
inference time. However, these models often re-
quire lengthy reasoning processes, making them
extremely costly, while the increased response time
severely impacts user satisfaction. These reasoning
models significantly increase the proportion of in-
ference costs in the overall LLM pipeline, driving
researchers to explore cheaper and faster inference
optimization methods.
Speculative sampling methods can reduce LLM
latency by partially parallelizing the generation pro-
cess. These methods rapidly generate draft tokens
and then verify them in parallel. This allows multi-
ple tokens to be produced in a single forward pass,
significantly reducing inference latency. In vanilla
speculative sampling, the draft model is a separate,
smaller LLM, typically a lower-parameter version
from the same series as the target model. This
arXiv:2503.01840v3  [cs.CL]  23 Apr 2025

Vicuna 13B LLaMA-Instruct 3.1 8B LLaMA-Instruct 3.3 70B DeepSeek R1 LLaMA 8B0
1
2
3
4
5Speedup
1.0x
1.9x 2.1x
3.1x
4.1x
5.6x
1.0x
3.6x
3.2x
4.4x
1.0x
2.8x
4.1x
1.0x
3.4x
5.0x
Vanilla Speculative sampling Medusa HASS EAGLE EAGLE-2 EAGLE-3
Figure 2: Speedup ratios of different methods at temperature=0. For the standard speculative sampling, Vicuna-13B
uses Vicuna-68M as the draft model. In Table 1, we present comparisons with additional methods, but this figure
only showcases a subset. Chat model’s evaluation dataset is MT-bench, and the reasoning model’s evaluation dataset
is GSM8K. DeepSeek R1 LLaMA 8B refers to DeepSeek-R1-Distill-LLaMA 8B.
draft model operates independently of the target
model. Unlike the vanilla speculative sampling,
EAGLE (Li et al., 2024c) reuses the top-layer fea-
tures of the target model (the features before the
LM head). It trains the draft model to autoregres-
sively predict the next feature and then uses the
target 

## Source: `raw-material/auto-ingested/https-arxiv-org-abs-2506-02153.txt`

SOURCE_URL: https://arxiv.org/abs/2506.02153

[2506.02153] Small Language Models are the Future of Agentic AI Skip to main content Search Submit Donate Log in Search arXiv Press Enter to search &middot; Advanced search --> Computer Science > Artificial Intelligence arXiv:2506.02153 (cs) [Submitted on 2 Jun 2025 ( v1 ), last revised 22 Sep 2026 (this version, v3)] Title: Small Language Models are the Future of Agentic AI Authors: Peter Belcak , Greg Heinrich , Shizhe Diao , Yonggan Fu , Xin Dong , Saurav Muralidharan , Yingyan Celine Lin , Pavlo Molchanov View a PDF of the paper titled Small Language Models are the Future of Agentic AI, by Peter Belcak and 7 other authors View PDF HTML (experimental) Abstract: Large language models (LLMs) are often praised for exhibiting near-human performance on a wide range of tasks and valued for their ability to hold a general conversation. The rise of agentic AI systems is, however, ushering in a mass of applications in which language models perform a small number of specialized tasks repetitively and with little variation. Here we lay out the position that small language models (SLMs) are sufficiently powerful, inherently more suitable, and necessarily more economical for many invocations in agentic systems, and are therefore the future of agentic AI. Our argumentation is grounded in the current level of capabilities exhibited by SLMs, the common architectures of agentic systems, and the economy of LM deployment. We further argue that in situations where general-purpose conversational abilities are essential, heterogeneous agentic systems (i.e., agents invoking multiple different models) are the natural choice. We discuss the potential barriers for the adoption of SLMs in agentic systems and outline a general LLM-to-SLM agent conversion algorithm. Our position, formulated as a value statement, highlights the significance of the operational and economic impact even a partial shift from LLMs to SLMs is to have on the AI agent industry. We aim to stimulate the discussion on the effective use of AI resources and hope to advance the efforts to lower the costs of AI of the present day. Calling for both contributions to and critique of our position, we commit to publishing all such correspondence at this https URL . Subjects: Artificial Intelligence (cs.AI) Cite as: arXiv:2506.02153 [cs.AI] &nbsp; (or arXiv:2506.02153v3 [cs.AI] for this version) &nbsp; https://doi.org/10.48550/arXiv.2506.02153 Focus to learn more arXiv-issued DOI via DataCite Submission history From: Peter Belcak [ view email ] [v1] Mon, 2 Jun 2025 18:35:16 UTC (132 KB) [v2] Mon, 15 Sep 2025 22:15:00 UTC (490 KB) [v3] Tue, 22 Sep 2026 02:53:31 UTC (594 KB) Full-text links: Access Paper: View a PDF of the paper titled Small Language Models are the Future of Agentic AI, by Peter Belcak and 7 other authors View PDF HTML (experimental) TeX Source view license Current browse context: cs.AI &lt;&nbsp;prev &nbsp; | &nbsp; next&nbsp;&gt; new | recent | 2025-06 Change to browse by: cs References &amp; Citations NASA ADS Google Scholar Semantic Scholar export BibTeX citation Loading... BibTeX formatted citation &times; loading... Data provided by: Bookmark Bibliographic Tools Bibliographic and Citation Tools Bibliographic Explorer Toggle Bibliographic Explorer ( What is the Explorer? ) Connected Papers Toggle Connected Papers ( What is Connected Papers? ) Litmaps Toggle Litmaps ( What is Litmaps? ) scite.ai Toggle scite Smart Citations ( What are Smart Citations? ) Code, Data, Media Code, Data and Media Associated with this Article alphaXiv Toggle alphaXiv ( What is alphaXiv? ) Links to Code Toggle CatalyzeX Code Finder for Papers ( What is CatalyzeX? ) DagsHub Toggle DagsHub ( What is DagsHub? ) GotitPub Toggle Gotit.pub ( What is GotitPub? ) Huggingface Toggle Hugging Face ( What is Huggingface? ) ScienceCast Toggle ScienceCast ( What is ScienceCast? ) Demos Demos Replicate Toggle Replicate ( What is Replicate? ) Spaces Toggle Hugging Face Spaces ( What is Spaces? ) Spaces Toggle TXYZ.AI ( What is TXYZ.AI? ) Related Papers Recommenders and Search Tools Link to Influence Flower Influence Flower ( What are Influence Flowers? ) Core recommender toggle CORE Recommender ( What is CORE? ) Author Venue Institution Topic About arXivLabs arXivLabs: experimental projects with community collaborators arXivLabs is a framework that allows collaborators to develop and share new arXiv features directly on our website. Both individuals and or

## Source: `raw-material/auto-ingested/nvidia-slm-agentic-ai-2506-02153.txt`

Small Language Models are the Future of Agentic AI
Peter Belcak1 Greg Heinrich1 Shizhe Diao1 Yonggan Fu1 Xin Dong1
Saurav Muralidharan1 Yingyan Celine Lin1,2 Pavlo Molchanov1
1NVIDIA Research 2Georgia Institute of Technology
agents-research@nvidia.com
Abstract
Large language models (LLMs) are often praised for exhibiting near-human per-
formance on a wide range of tasks and valued for their ability to hold a general
conversation. The rise of agentic AI systems is, however, ushering in a mass of
applications in which language models perform a small number of specialized tasks
repetitively and with little variation.
Here we lay out the position that small language models (SLMs) are sufficiently
powerful, inherently more suitable, and necessarily more economical for many
invocations in agentic systems, and are therefore the future of agentic AI. Our
argumentation is grounded in the current level of capabilities exhibited by SLMs,
the common architectures of agentic systems, and the economy of LM deployment.
We further argue that in situations where general-purpose conversational abilities
are essential, heterogeneous agentic systems (i.e., agents invoking multiple different
models) are the natural choice. We discuss the potential barriers for the adoption
of SLMs in agentic systems and outline a general LLM-to-SLM agent conversion
algorithm.
Our position1, formulated as a value statement, highlights the significance of
the operational and economic impact even a partial shift from LLMs to SLMs
is to have on the AI agent industry. We aim to stimulate the discussion on
the effective use of AI resources and hope to advance the efforts to lower
the costs of AI of the present day. Calling for both contributions to and cri-
tique of our position, we commit to publishing all such correspondence at
research.nvidia.com/labs/lpr/slm-agents.
1 Introduction
The deployment of agentic artificial intelligence is on a meteoric rise. Recent surveys show that more
than a half of large IT enterprises are actively using AI agents, with 21% having adopted just within
the last year [14]. Aside from the users, markets also see substantial economic value in AI agents: As
of late 2024, the agentic AI sector had seen more than USD 2bn in startup funding, was valued at
USD 5.2bn, and was expected to grow to nearly USD 200bn by 2034 [46, 51]. Put plainly, there is a
growing expectation that AI agents will play a substantial role in the modern economy.
The core components powering most modern AI agents are (very) large language models [52, 48]. It
is the LLMs that provide the foundational intelligence that enables agents to make strategic decisions
about when and how to use available tools, control the flow of operations needed to complete tasks,
and, if necessary, to break down complex tasks into manageable subtasks and to perform reasoning
for action planning and problem-solving [52, 17]. A typical AI agent then simply communicates with
a chosen LLM API endpoint by making requests to centralized cloud infrastructure that hosts these
models [52].
1The views and positions expressed in this paper are those of the authors and do not necessarily reflect the
views or positions of any entities they represent.
Preprint. Under review.
arXiv:2506.02153v3  [cs.AI]  22 Sep 2026

LLM API endpoints are specifically designed to serve a large volume of diverse requests using one
generalist LLM. This operational model is deeply ingrained in the industry. In fact, it forms the
foundation of substantial capital investment in the hosting cloud infrastructure – estimated at USD
57bn [16]. It is anticipated that this operational model will remain the cornerstone of the industry and
that the large initial investment will deliver returns comparable to traditional software and internet
solutions within 3-4 years [57].
In this work, we recognize the dominance of the standard operational model but verbally challenge
one of its aspects, namely the custom that the agents’ requests to access language intelligence are –
in spite of their comparative simplicity – handled by singleton choices of generalist LLMs. We state
(Section 2), argue (Section 3), and defend (Section 4) the position that the small, rather than large,
language models are the future of agentic AI. We, however, recognize the business commitment
and the now-legacy praxis that is the cause for the contrary state of the present (Section 5). In remedy,
we provide an outline of a conversion algorithm for the migrati

## Source: `raw-material/auto-ingested/phi4-technical-report-2412-08905.txt`

Phi-4 Technical Report
Marah Abdin Jyoti Aneja Harkirat Behl S´ebastien Bubeck
Ronen Eldan Suriya Gunasekar Michael Harrison Russell J. Hewett
Mojan Javaheripi Piero Kauffmann James R. Lee Yin Tat Lee
Yuanzhi Li Weishung Liu Caio C. T. Mendes Anh Nguyen
Eric Price Gustavo de Rosa Olli Saarikivi Adil Salim
Shital Shah Xin Wang Rachel Ward Yue Wu
Dingli Yu Cyril Zhang Yi Zhang
Microsoft Research
Abstract
We present phi-4, a 14-billion parameter language model developed with a training recipe that
is centrally focused on data quality. Unlike most language models, where pre-training is based pri-
marily on organic data sources such as web content or code, phi-4 strategically incorporates synthetic
data throughout the training process. While previous models in the Phi family largely distill the
capabilities of a teacher model (specifically GPT-4), phi-4 substantially surpasses its teacher model
on STEM-focused QA capabilities, giving evidence that our data-generation and post-training tech-
niques go beyond distillation. Despite minimal changes to the phi-3 architecture, phi-4 achieves strong
performance relative to its size – especially on reasoning-focused benchmarks – due to improved data,
training curriculum, and innovations in the post-training scheme.
1 Introduction
Recent advancements in Large Language Models (LLMs) have shown that significant improvements in
data quality can rival, and sometimes surpass, the performance gains traditionally achieved by scaling
compute with model and dataset size. Building on the success of the Phi family [GZA+23, LBE+23,
JBA+23, AAA+24], we introduce phi-4, a 14-billion parameter model that further advances performance
of small language models by introducing innovative synthetic data generation methods for reasoning-
focused tasks, by optimizing the training curriculum and data mixture, and by introducing new tech-
niques in post-training.
Synthetic data constitutes the bulk of the training data for phi-4 and is generated using a diverse
array of techniques, including multi-agent prompting, self-revision workflows, and instruction reversal.
These methods enable the construction of datasets that induce stronger reasoning and problem-solving
abilities in the model, addressing some of the weaknesses in traditional unsupervised datasets. Synthetic
data in phi-4 also plays a crucial role in post-training, where techniques such as rejection sampling and
a novel approach to Direct Preference Optimization (DPO) are employed to refine the model’s outputs.
The development of phi-4 is guided by three core pillars:
1. Synthetic Data for Pretraining and Midtraining: High-quality synthetic datasets are de-
signed to prioritize reasoning and problem-solving, carefully generated to ensure diversity and
1
arXiv:2412.08905v1  [cs.CL]  12 Dec 2024

Small models Large models
phi-4
14b
phi-3
14b
Qwen 2.5
14b instruct
GPT
4o-mini
Llama-3.3
70b instruct
Qwen 2.5
72b instruct
GPT
4o
simple-evals
MMLU 84.8 77.9 79.9 81.8 86.3 85.3 88.1
GPQA 56.1 31.2 42.9 40.9 49.1 49.0 50.6
MATH 80.4 44.6 75.6 73.0 66.31 80.0 74.6
HumanEval 82.6 67.8 72.1 86.2 78.91 80.4 90.6
MGSM 80.6 53.5 79.6 86.5 89.1 87.3 90.4
SimpleQA 3.0 7.6 5.4 9.9 20.9 10.2 39.4
DROP 75.5 68.3 85.5 79.3 90.2 76.7 80.9
MMLUPro 70.4 51.3 63.2 63.4 64.4 69.6 73.0
HumanEval+ 82.8 69.2 79.1 82.0 77.9 78.4 88.0
ArenaHard 75.4 45.8 70.2 76.2 65.5 78.4 75.6
LiveBench 47.6 28.1 46.6 48.1 57.6 55.3 57.6
IFEval 63.0 57.9 78.7 80.0 89.3 85.0 84.8
PhiBench
(internal) 56.2 43.9 49.8 58.7 57.1 64.6 72.4
Table 1: Performance of phi-4 on a set of standard benchmarks. The first set of benchmarks uses OpenAI’s
simple-evals framework [Ope24b], specifying the prompts/extraction/temperature=0.5. We compare to small
models of similar inference cost, as well as to larger models.
relevance. We change our training curriculum and create new pretraining and midtraining data
mixtures to increase the allocation of synthetic tokens, compared to older generations of phi.
2. Curation and Filtering of High-Quality Organic Data: We meticulously curate and filter
organic2 data sources, including web content, licensed books, and code repositories to extract seeds
for the synthetic data pipeline that encourage high-depth reasoning and prioritize educational
value (to the model). These seeds form the foundation of the synthetic generation pipeline. To
complement these synthetic datasets, we also filter the web for high-quality data (in terms of
knowledge and reasoning) to use directly

## Source: `raw-material/auto-ingested/routellm-cascade-routing-2406-18665.txt`

Published as a conference paper at ICLR 2025
ROUTELLM: LEARNING TO ROUTE LLMS WITH
PREFERENCE DATA
Isaac Ong∗1 Amjad Almahairi∗2 Vincent Wu1 Wei-Lin Chiang1 Tianhao Wu1
Joseph E. Gonzalez1 M Waleed Kadous3 Ion Stoica1,2
1UC Berkeley 2Anyscale 3Canva
ABSTRACT
Large language models (LLMs) excel at a wide range of tasks, but choosing the
right model often involves balancing performance and cost. Powerful models offer
better results but are expensive, while smaller models are more cost-effective but
less capable. To address this trade-off, we introduce a training framework for
learning efficient router models that dynamically select between a stronger and
weaker LLM during inference. Our framework leverages human preference data
and employs data augmentation techniques to enhance performance. Evaluations
on public benchmarks show that our approach can reduce costs by over 2 times
without sacrificing response quality. Moreover, our routers exhibit strong general-
ization capabilities, maintaining performance even when routing between LLMs
not included in training. This highlights the potential of our framework to deliver
cost-effective, high-performance LLM solutions.
1 INTRODUCTION
Recent advances in large language models (LLMs) have demonstrated remarkable capabilities across
a wide range of natural language tasks. From open-ended conversation and question answering to
text summarization and code generation, LLMs have demonstrated an impressive level of fluency and
understanding (Achiam et al., 2023; Bubeck et al., 2023). This rapid progress has been enabled by a
combination of architectural innovations, such as the Transformer architecture (Vaswani et al., 2017),
as well as scaling up data and training infrastructure (Brown et al., 2020; Radford et al., 2019).
However, not all LLMs are created equal—there exists wide variation in the sizes of different LLMs,
which in turn affects the resources required to serve them. LLMs also differ in terms of the data on
which they are trained, which in turn leads to variations in the strengths, weaknesses, and capabilities
of different models. Broadly speaking, larger models tend to be more capable but come at a higher
cost, while smaller models tend to be less capable but cheaper to serve.
This heterogeneous landscape presents a dilemma in the practical deployment of LLMs. Although
routing all user queries to the largest and most capable model ensures high-quality results, it is
prohibitively expensive. Conversely, routing queries to smaller models can save costs—by more than
50x (e.g., Claude-3 Haiku vs. Opus1)—but may result in lower quality responses, as the smaller
model may not handle complex queries effectively.
LLM routing (Ding et al., 2024; Hu et al., 2024) offers an effective solution by first processing each
user query through a router, which then determines the most suitable LLM to handle the query. The
router can direct simpler queries to smaller models and more complex ones to larger models, thereby
balancing response quality with cost efficiency.
Achieving optimal LLM routing—maximizing quality within a cost constraint or minimizing cost
for a target quality—is challenging. An ideal LLM router must (1) optimize response quality while
invoking a single LLM per query, minimizing cost and latency as compared to multi-LLM approaches;
(2) generalize to out-of-domain queries without needing separate routers for different domains; and
(3) work across a broad range of LLMs without retraining, ensuring flexibility as the LLM landscape
evolves.
∗Equal contribution. Correspondence to isaacong@berkeley.edu, anm@anyscale.com.
1Per one million output tokens: Haiku ($1.25) vs. Opus ($75)
1
arXiv:2406.18665v4  [cs.LG]  23 Feb 2025

Published as a conference paper at ICLR 2025
Figure 1: Routing performance/cost trade-off between GPT-4 and Mixtral-8x7B. (left) We demonstrate
several routers that outperform the random baseline on OOD eval GSM8K. (center) We demonstrate
improvement in router performance through data augmentation, denoted by (A), on MT Bench.
(right) We display the main metrics we consider: call-performance threshold (CPT, denoted in green)
and average performance gain recovered (APGR, denoted by the blue shaded region).
In this work, we introduce a principled framework for learning LLM routers from preference data.
Our approach involves routing between two classes of models: (1) strong models, which provide
high-quality responses at a high cost (e.g., GPT-4), and (2) w

## Source: `raw-material/auto-ingested/slm-survey-2501-05465.txt`

Small Language Models (SLMs) Can Still Pack a Punch: A Living
Survey*
Shreyas Subramanian
Fall 2026 edition (2026.4)
Abstract
This is the Fall 2026 edition (2026.4, arXiv v3). The latest edition and changelog are at https://github.com/
w601sxs/slm-living-survey. As foundation AI models continue to increase in size, an important question arises -
is massive scale the only path forward? This survey of about 300 papers presents a family of Small Language Models
(SLMs), mostly from 1 to 14 billion parameters together with mixture-of-experts models that activate a few billion
parameters per token, that demonstrate smaller models can perform as well, or even outperform large models. We
explore task agnostic, general purpose SLMs, task-specific SLMs and techniques to create SLMs that can guide the
community to build models while balancing performance, efficiency, scalability and cost. Furthermore we define and
characterize SLMs’ effective sizes, representing increased capability with respect to LLMs. This edition adds four
views across all surveyed works: an atlas of the literature by area and year, a matrix of the training recipes reported by
22 SLM families from 2024 to 2026, a teacher-to-student distillation family tree, and the Punch Index, which shows
that effective-size claims against references of known size have grown even as the largest early claims are explained by
estimated reference sizes.
1 Introduction
Large Language Models (LLMs) refer to Transformer-based language models (from [110]) with billions of parameters,
which exhibit surprising abilities not present in smaller models. LLMs have had far reaching impact on academic
research related to Language modeling as well as industry adoption. Several papers and surveys cover traditional LLMs
- for example [121] by Zhao et al. provides a comprehensive review of recent advances in LLMs. The paper discusses
key techniques for developing LLMs, including scaling laws, emergent abilities, distributed training algorithms, eliciting
abilities through prompting, and aligning models to human values. The review also covers recent progress in pre-training,
adaptation, utilization, and capability evaluation of LLMs. Other recent surveys on LLMs such as [84] also cover similar
topics, but additionally explores practical applications, productivity tools, prompting techniques, limitations and future
challenges. Surveys such as [84, 104, 53] all generally cover models that have more than 10B parameters, referred to as
Large or Foundational models with a cursory mention of smaller models for language modeling. Independently, there
has been a growing interest in smaller language models. To the best of our knowledge, this paper presents a unique
view on SLMs released recently which perform as well, or sometimes outperform larger counterparts. In summary, the
main contributions are as follows:
[2026.4] Figure 1 maps the works cited in this edition by area and year, and serves as a visual table of contents: each
row corresponds to a part of Sections 2–5, and the dots added in this edition show where the field has moved since the
2026 edition.
• We present an in-depth analysis of recent advancements in SLMs, highlighting specific SLMs with their design,
architecture, and the innovative techniques that enable them to achieve performance comparable to, or in some
cases, surpassing that of larger models.
• We categorize various SLMs based on their size, application domains, performance and training techniques,
providing a comprehensive overview of the current SLM landscape and illustrating how these models can be
effectively utilized in resource-constrained environments. Figure 1 maps the surveyed works onto these categories.
*Edition 2026.4 (Fall 2026) · arXiv:2501.05465v3 · supersedes v2 (2026 edition)
1
arXiv:2501.05465v3  [cs.CL]  5 Dec 2026

≤2022 2023 2024 2025 2026
Model families (§2.1) 61
Hybrid, diffusion, MoE (§2.1) 21
Task-specific SLMs (§2.2) 50
Domain-specific SLMs (§2.3) 26
Distillation, imitation (§3.1) 21
RL, test-time scaling (§3.2, 4.1) 10
Data strategies (§3.4) 6
Quantization, pruning (§3.5) 11
Speculative drafting (§4.2) 18
Agents, routing, System-1 (§4.3, 4.4) 31
On-device deployment (§4.5) 9
Evaluation, effective size (§5) 12
Surveys and background (§7) 26
carried over from earlier editions (148) added in edition 2026.4 (154)
Figure 1: [2026.4] The SLM Atlas: each dot is one of the 302 works cited in this survey, placed in the area where it is first
discussed and in

## Source: `raw-material/frontier-sources/01-gemma4-ministral3-granite42-slm-landscape.md`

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
