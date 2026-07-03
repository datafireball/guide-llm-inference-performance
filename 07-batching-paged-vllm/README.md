# Module 7 — Batching, Continuous Batching & PagedAttention (vLLM)

> ▶ **Work through this module in the notebook:** [`07_batching_paged.ipynb`](07_batching_paged.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** stop optimizing one stream and start optimizing a *server*. This is the
biggest **throughput** jump in the curriculum — often **10–24×** over naive serving —
and it's where "inference performance" becomes "inference *systems*."

---

## Concept

Decode reads the whole model per token for *one* sequence. That weight-read is
**wasted** if only one sequence uses it. **Batching** runs *B* sequences through the
same weight-read → throughput scales with B until you hit compute/memory limits.
This raises arithmetic intensity (Module 0) — the GPU finally does real work per byte.

Three levels, each fixing the previous one's waste:

1. **Static batching** — group B requests, run to completion together. Problem:
   the batch waits for its *slowest* member; finished sequences leave GPU idle.
   (Raschka's Qwen3 batched size-8 → 351 tok/s shows the raw win.)

2. **Continuous (in-flight) batching** — the scheduler swaps *finished* sequences
   out and *new* ones in at the token level, so the batch is always full. This is
   **Orca**'s contribution and the single biggest serving throughput lever.

3. **PagedAttention** — the KV cache is the memory bottleneck to batching. Naive
   serving pre-allocates a contiguous max-length KV block per sequence → massive
   internal fragmentation, so you can't fit many sequences. **PagedAttention**
   (vLLM) manages KV cache like **OS virtual memory**: non-contiguous fixed-size
   *pages*, allocated on demand, shared via copy-on-write (e.g. across beams / shared
   prefixes). Fragmentation drops from ~60–80% to <4%, so you fit far more concurrent
   sequences → far more batching → far more throughput.

```
static:      [====slow====]  finished seqs idle ▓▓▓▓  -> GPU underutilized
continuous:  [==][====][=][======]  slots refilled per-token -> GPU always busy
paged KV:    seq A -> pages 3,7,1   seq B -> pages 2,9   (like virtual memory)
```

## Why it's faster

Batching amortizes each weight-read across B sequences (throughput ∝ B). Continuous
batching keeps B maximal at all times. PagedAttention removes the KV fragmentation
that caps B. Together: order-of-magnitude throughput at fixed latency SLO.

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Yu et al., [*Orca: A Distributed Serving System for Transformer-Based Generative Models*](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022) — **continuous / iteration-level batching**.
- Kwon et al., [*Efficient Memory Management for LLM Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (SOSP 2023) — **vLLM**. Repo: [`vllm-project/vllm`](https://github.com/vllm-project/vllm).
- vLLM docs: [*Automatic Prefix Caching*](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html), [*chunked prefill*](https://docs.vllm.ai/).
- Raschka Qwen3 batched-inference notebook ([`ch05/11_qwen3`](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3)) — the from-scratch static-batching baseline.

## Explain-it-back

1. Why does batching raise throughput but not (much) single-stream latency? Tie it to arithmetic intensity.
2. What exactly does static batching waste that continuous batching recovers, and at what granularity does the swap happen?
3. What is the analogy between PagedAttention and OS virtual memory? What's a "page" here, and what does copy-on-write buy you?
4. What caps the maximum batch size in practice, and how do Modules 5–6 raise that cap?
5. Throughput vs latency is a tradeoff dial — how do batch size and an SLO set the operating point?

## Next → `08-speculative-decoding/`
