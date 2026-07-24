# Inference Engineering for Generative AI

A hands-on learning repository for understanding how generative AI models run
in production: memory, latency, batching, serving runtimes, benchmarking, GPU
performance, and infrastructure.

The goal is not to collect tutorials or hide the work behind abstractions. Each
topic should produce:

1. A prediction about system behavior.
2. A small implementation or controlled experiment.
3. Measurements that confirm or challenge the prediction.
4. A written explanation published on Substack.

## Learning principles

- **Correctness before performance.** Prove that an optimization preserves the
  expected output before benchmarking it.
- **Measure instead of guessing.** Record latency, throughput, memory, workload,
  hardware, and configuration.
- **Change one variable at a time.** Otherwise, a faster result teaches very
  little.
- **Start small.** Understand the mechanism on an M4 Mac Mini before paying for
  a larger GPU.
- **Reproduce on CUDA.** Local MLX experiments teach the idea; rented NVIDIA
  GPUs teach production constraints.
- **Write to clarify.** If an experiment cannot be explained simply, it
  probably is not understood yet.

## Scope: generative AI production systems

Inference engineering is not limited to large language models. This repository
studies the runtime and infrastructure techniques required to operate
generative models across modalities:

- Autoregressive text and code models
- Vision-language and other multimodal models
- Image and video generation models
- Speech recognition and text-to-speech models
- Embedding and reranking models that support generative systems

Many systems concerns are shared across these workloads:

- Batching and concurrency
- Caching and reuse
- Quantization and reduced-precision execution
- Parallelism and communication
- Memory capacity and bandwidth
- Scheduling and workload isolation
- Latency, throughput, cost, and quality trade-offs
- Autoscaling, cold starts, observability, and reliability

The model-level mechanics and useful metrics still vary by modality. KV caching,
prefill, decode, and token throughput are central to autoregressive models.
Diffusion models introduce denoising steps, latent resolution, and guidance.
Streaming audio introduces chunking and real-time factor. Video generation
introduces large spatiotemporal latent or token sequences and different
parallelism requirements.

Autoregressive language models are the first learning vehicle because their
inference loop makes many foundational systems concepts easy to inspect. They
are the starting point, not the boundary of inference engineering.

## Deep-ML practice spine

The [Deep-ML Inference Engineering
collection](https://www.deep-ml.com/collections/Inference%20Engineering) is the
guided foundation for this roadmap. Its theory-first coding problems provide a
useful bridge between reading about a concept and experimenting with it inside
a real inference stack.

The learning loop is:

```text
Read the theory
      ↓
Write a prediction or intuition
      ↓
Solve the focused coding problem
      ↓
Review correctness and edge cases
      ↓
Combine related concepts in a real experiment
      ↓
Publish the findings on Substack
```

Deep-ML problems are not a substitute for systems experiments. They establish
the mechanism; the MLX, CUDA, serving-runtime, and modality-specific phases test
how the mechanism behaves in practice.

### Priority path through the collection

The collection is broad. The initial path uses autoregressive language-model
inference to build the shared foundations:

1. **Model evaluation**
   - Perplexity
   - MMLU log-probability scoring
2. **Latency and throughput**
   - P50, P95, and P99 latency
   - TTFT, ITL, and tokens per second
   - End-to-end latency decomposition
3. **Mathematical building blocks**
   - Matrix-vector and matrix-matrix multiplication
   - Softmax and log-softmax
4. **Transformer mechanics**
   - Tokenization
   - Positional embeddings and RoPE
   - RMSNorm and residual connections
5. **Attention**
   - Self-attention
   - Multi-head attention
   - Masked attention
   - Grouped-query attention
   - KV caching
6. **Inference bottlenecks**
   - Arithmetic intensity
   - Compute-bound versus memory-bound execution
   - Roofline analysis
7. **Serving mechanics**
   - Static and continuous batching
   - Quantization
   - KV-cache memory budgeting
   - Prefix caching
   - Speculative decoding

Fine-tuning and distillation can wait until they support a specific learning
goal. Diffusion, vision, audio, and video problems return in the
modality-extension phase after the shared runtime foundations are established.

### How agents should be used

For the focused coding problems:

1. Make a genuine attempt without an agent writing the solution.
2. Record the expected inputs, outputs, shapes, and edge cases.
3. Run the platform tests.
4. Ask an agent to review the completed solution and identify mistakes or
   missing cases without replacing it wholesale.
5. Save the explanation and lesson learned, not merely the final code.

Agents can take a larger role in experiment scaffolding, test harnesses, data
collection, plotting, and editing Substack drafts after the underlying concept
is understood.

### Perplexity checkpoint

Perplexity is the exponentiated average negative log-likelihood:

```text
PPL = exp(average negative log-likelihood)
```

Lower perplexity means the model assigned higher probability to the observed
tokens and was therefore less surprised by that data. “Lower is better” is only
a safe comparison when the held-out dataset, tokenizer, context treatment, and
evaluation procedure are compatible. Perplexity measures next-token likelihood;
it does not directly measure instruction following, reasoning, factuality, or
safety.

## Roadmap

The schedule is intentionally flexible. A phase is complete when its exit
criteria are met, not when a calendar week ends.

### Phase 1 — Inference metrics

**Questions**

- What is the difference between latency and throughput?
- How do time to first token (TTFT) and time per output token (TPOT) relate to
  prefill and decode?
- Which corresponding latency and throughput units are useful for image,
  speech, and video generation?
- Why can a system improve throughput while making an individual request
  slower?
- What workload information must accompany a benchmark result?

**Experiment**

Build a small timing harness around an existing local model. Separate model
loading, prefill, and decoding time. Run the same prompt more than once to
observe warm-up effects.

**Record**

- Input and output token counts
- TTFT
- TPOT or inter-token latency
- End-to-end latency
- Output tokens per second
- Model, precision, hardware, and software versions

**Substack post**

> Generative AI Inference Metrics I Kept Confusing—and What They Actually
> Measure

**Exit criteria**

Explain which metric matters for an interactive chat request, which matters for
an offline batch job, and why a benchmark without workload details is
incomplete.

---

### Phase 2 — KV cache from scratch with MLX

**Questions**

- What exactly is stored in a KV cache?
- Why does it accelerate decoding but not eliminate prefill?
- Which dimensions make KV-cache memory grow?
- Why should cached and uncached decoding produce equivalent results?

**Experiment**

Implement a minimal causal-attention layer in MLX with two decoding paths:

1. Recompute keys and values for every previous token.
2. Compute keys and values only for the new token and append them to a cache.

Start with:

```text
batch size   = 1
hidden size  = 128
heads        = 4
sequence     = 64 tokens
```

Assert that cached and uncached outputs are numerically close. Then benchmark
prompt lengths of 64, 256, and 1,024 tokens while generating a fixed number of
new tokens.

**Substack post**

> I Implemented a KV Cache From Scratch on an M4 Mac Mini

**Exit criteria**

Draw the cache tensor shape from memory, calculate its approximate size, and
explain why uncached decoding performs increasing amounts of repeated work.

---

### Phase 3 — Real-model inference with MLX

**Questions**

- How do the concepts from the toy implementation appear in a real model?
- How do quantization and model size affect memory and latency?
- What changes between cold and warm execution?
- How does batch size affect throughput and memory?

**Experiment**

Run a small open model through MLX and vary one dimension at a time:

```text
prompt length: 128, 512, 2,048
output length: fixed
batch size:    1, 2, 4
precision:     one baseline plus one quantized variant
```

Compare observations with the predictions made before each run.

**Substack post**

> What Happens to Local Language-Model Inference as Context and Batch Size Grow?

**Exit criteria**

Explain the difference between model-weight memory, KV-cache memory, temporary
working memory, and total process memory.

---

### Phase 4 — CUDA and rented GPU fundamentals

**Questions**

- How is discrete GPU VRAM different from Apple unified memory?
- What data must move between CPU memory and VRAM?
- What causes a CUDA out-of-memory failure?
- Why are warm-up and synchronization important when timing GPU operations?

**Experiment**

Reproduce the KV-cache and real-model experiments on a rented NVIDIA GPU using
PyTorch and Hugging Face. Keep the model, prompts, generation length, and
precision as comparable as practical.

Monitor:

- Allocated and reserved VRAM
- GPU utilization
- Model loading time
- Prefill and decode latency
- Cache growth
- Idle resources that continue to incur cost

**Substack post**

> From MLX to CUDA: Reproducing My KV-Cache Experiment on a Rented GPU

**Exit criteria**

Explain why the MLX and CUDA measurements differ without treating either result
as universally representative.

---

### Phase 5 — Serving a model with vLLM

**Questions**

- What does a serving engine do beyond calling `model.generate()`?
- What is continuous batching?
- How does PagedAttention manage KV-cache memory?
- What happens when multiple requests have different prompt and output lengths?

**Experiment**

Serve a small model behind an OpenAI-compatible vLLM endpoint. Begin with one
request, then introduce concurrent clients with mixed request lengths.

Observe:

- Queueing time
- TTFT
- TPOT
- Request throughput
- Token throughput
- Active and waiting sequences
- KV-cache utilization

**Substack post**

> From `generate()` to a Real Inference Server: My First vLLM Deployment

**Exit criteria**

Explain continuous batching and PagedAttention in your own words, including
which problem each one solves.

---

### Phase 6 — Benchmarking and workload design

**Questions**

- What makes a benchmark representative rather than merely repeatable?
- How do request rate, concurrency, prompt length, and output length interact?
- What are open-loop and closed-loop load generation?
- Which percentiles reveal tail-latency problems?

**Experiment**

Create named workloads with explicit distributions rather than one generic
request loop. Begin with text generation, then adapt the method to other
modalities:

1. Interactive chat: short-to-medium prompts with latency-sensitive users.
2. Long-context analysis: large prefills with moderate outputs.
3. Offline generation: throughput-focused requests with relaxed latency.
4. Image generation: varying batch size, resolution, and denoising steps.
5. Streaming speech: different chunk sizes and concurrent streams.
6. Video generation: varying duration, resolution, and frame count.

For each workload, increase offered load until latency degrades or the server
reaches saturation.

Report medians and tail percentiles rather than only averages.

**Substack post**

> I Load-Tested a Generative AI Service and Found Its Saturation Point

**Exit criteria**

Given a benchmark chart, identify whether the system is compute-bound,
memory-capacity-bound, memory-bandwidth-bound, or queueing under excess demand—or
state what additional evidence is required.

---

### Phase 7 — Optimization experiments

Investigate optimizations individually rather than enabling everything at
once.

Potential studies:

- Quantization
- Prefix caching
- Chunked prefill
- Maximum batched token configuration
- Scheduler behavior
- Speculative decoding
- Tensor parallelism

For every optimization:

1. Describe the mechanism.
2. Predict which workloads should benefit.
3. Define a baseline.
4. Change only the relevant configuration.
5. Measure benefits and regressions.
6. Document where the optimization is ineffective.

**Substack post series**

> Prefix Caching: When It Helps and When It Does Absolutely Nothing

> Quantization Made My Model Smaller—But Did It Make Inference Faster?

**Exit criteria**

Recommend an optimization only with a workload, objective, and measured
trade-off attached.

---

### Phase 8 — Modality extensions

Apply the shared inference-engineering method to at least one non-text
generative workload.

Potential tracks:

- **Vision-language models:** visual token counts, preprocessing, prefill cost,
  and mixed text-image requests
- **Image generation:** denoising schedules, latent resolution, classifier-free
  guidance, and images per second
- **Speech recognition and generation:** streaming chunks, time to first audio,
  and real-time factor
- **Video generation:** latent-memory growth, frame count, context parallelism,
  and time to first frame

**Experiment**

Choose one modality and decompose a request into its major runtime stages.
Measure how one workload dimension—such as resolution, duration, steps, or
visual-token count—changes latency, throughput, and memory.

**Substack post**

> Inference Engineering Beyond Text: Profiling My First [Image, Audio, Video, or
> Multimodal] Model

**Exit criteria**

Explain which techniques transferred directly from language-model serving,
which required a modality-specific equivalent, and which metrics had to change.

---

### Phase 9 — Capstone benchmark report

Design a reproducible comparison of two configurations, serving engines, model
variants, or GPUs.

The report must include:

- The question and hypothesis
- Hardware and software configuration
- Dataset or synthetic workload distribution
- Warm-up and measurement procedure
- Latency percentiles
- The modality-appropriate throughput unit
- Memory usage
- Cost estimate
- Limitations and likely sources of error
- Raw results and scripts required for reproduction

**Substack post**

Publish the report as a complete technical case study rather than a tool
overview.

**Exit criteria**

Another person can clone the repository, follow the documented procedure, and
produce a comparable result.

## Repository structure

```text
inference-engineering/
├── 01-metrics/
├── 02-kv-cache-mlx/
├── 03-mlx-real-model/
├── 04-cuda-kv-cache/
├── 05-vllm-serving/
├── 06-load-testing/
├── 07-optimizations/
├── 08-modality-extension/
├── 09-capstone/
├── posts/
│   └── drafts/
├── results/
└── README.md
```

Each experiment directory should eventually contain:

```text
README.md          # question, hypothesis, method, findings
src/               # implementation
tests/             # correctness checks
benchmark.py       # repeatable benchmark entry point
results/           # raw measurements
figures/           # generated charts
environment.md     # hardware and software details
```

## Experiment template

Use this before writing code:

```markdown
# Experiment title

## Question
What am I trying to understand?

## Hypothesis
What do I expect, and why?

## Variables
- Independent:
- Dependent:
- Controlled:

## Environment
- Hardware:
- Model:
- Precision:
- Framework:
- Relevant versions:

## Procedure
Exact reproducible steps.

## Results
Raw data and plots.

## Interpretation
What happened, and what evidence supports the explanation?

## Limitations
What can this experiment not establish?

## Next experiment
What uncertainty remains?
```

## Immediate next milestone

The current task is to follow the focused Deep-ML path from model evaluation to
attention, then use that foundation for **Phase 2: KV cache from scratch with
MLX**.

### Guided foundations

- [x] Calculate perplexity for a language model.
- [ ] Explain when two perplexity scores are meaningfully comparable.
- [ ] Complete MMLU log-probability scoring.
- [ ] Complete the latency and throughput problems.
- [ ] Refresh matrix multiplication, softmax, and log-softmax.
- [ ] Complete tokenization, positional embedding, and RoPE problems.
- [ ] Complete RMSNorm and residual-connection problems.
- [ ] Implement self-attention, multi-head attention, and masked attention.
- [ ] Implement grouped-query attention.
- [ ] Complete the Deep-ML KV-cache problem.

### First systems experiment

- [ ] Create the `02-kv-cache-mlx` experiment directory.
- [ ] Write the question and hypothesis before implementing anything.
- [ ] Implement uncached causal decoding.
- [ ] Implement cached causal decoding.
- [ ] Add a numerical-equivalence test.
- [ ] Print and explain every cache dimension.
- [ ] Benchmark three prompt lengths.
- [ ] Record raw results.
- [ ] Produce one latency chart and one memory chart.
- [ ] Draft the Substack post from the experiment notes.

## What “done” means

This repository is successful if it shows a progression from intuition to
implementation to evidence. The number of frameworks covered matters less than
whether each result is understood, measured, reproducible, and explained
clearly.
