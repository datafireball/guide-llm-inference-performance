# Module 9 — Production Serving Stacks & Distributed Inference

> ▶ **Work through this module in the notebook:** [`09_serving_distributed.ipynb`](09_serving_distributed.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** put it all together at scale. Compare the production engines, understand
multi-GPU parallelism, and learn the serving-system techniques (prefix caching,
chunked prefill, prefill/decode disaggregation) that top labs run. This is the
"operate inference like an expert" module — mostly on **Modal** (A100/H100, multi-GPU).

---

## The serving engines (know when to reach for each)

| Engine | Strengths | Reach for it when |
|---|---|---|
| **vLLM** | PagedAttention, continuous batching, huge model/feature coverage, OpenAI API | default high-throughput GPU serving |
| **SGLang** | RadixAttention (automatic prefix-cache tree), fast structured output | heavy shared-prefix / agentic / structured workloads |
| **TensorRT-LLM** | NVIDIA-optimized kernels, FP8, in-flight batching | max perf on NVIDIA, willing to compile per-model |
| **TGI** (HF) | production-hardened, easy HF integration | HF-centric deployments |
| **llama.cpp / GGUF** | CPU + consumer GPU, tiny footprint, k-quants | edge, laptops, CPU-only, local dev |

## Distributed parallelism (when the model or load exceeds one GPU)

- **Tensor parallelism (TP)** — split each layer's matmuls *across* GPUs (Megatron
  style); all-reduce per layer. Needs fast interconnect (NVLink). Splits memory *and*
  compute per token — reduces latency.
- **Pipeline parallelism (PP)** — put different *layers* on different GPUs; micro-batch
  through the pipeline. Cheaper interconnect, but has bubbles; mainly for capacity.
- **Expert parallelism (EP)** — for MoE, shard experts across GPUs.
- **Data/replica parallelism** — many copies for throughput/HA (the scheduler's job).

## Serving-system techniques

- **Prefix caching** — reuse KV for shared prompt prefixes across requests (system
  prompts, few-shot examples, chat history). vLLM automatic prefix caching; SGLang's
  **RadixAttention** generalizes it to a radix tree of cached prefixes.
- **Chunked prefill** — split a long prefill into chunks interleaved with decode
  steps so one huge prompt doesn't stall everyone's tokens (latency fairness).
- **Prefill/decode disaggregation** — run *prefill* (compute-bound) and *decode*
  (bandwidth-bound) on **separate** GPU pools tuned for each, streaming the KV cache
  between them (DistServe, Splitwise). Removes prefill/decode interference; the
  current frontier of large-scale serving.

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Shoeybi et al., [*Megatron-LM*](https://arxiv.org/abs/1909.08053) (2019) — tensor parallelism.
- Zheng et al., [*SGLang / RadixAttention*](https://arxiv.org/abs/2312.07104) (2023) + [repo](https://github.com/sgl-project/sglang).
- Zhong et al., [*DistServe*](https://arxiv.org/abs/2401.09670) (2024) & Patel et al., [*Splitwise*](https://arxiv.org/abs/2311.18677) (2023) — prefill/decode disaggregation.
- Agrawal et al., [*Sarathi-Serve*](https://arxiv.org/abs/2403.02310) (2024) — chunked prefill.
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM), [TGI](https://github.com/huggingface/text-generation-inference), [vLLM distributed docs](https://docs.vllm.ai/en/latest/serving/distributed_serving.html).

## Explain-it-back

1. Tensor vs pipeline parallelism — what does each split, what interconnect does each need, and which reduces *latency* vs adds *capacity*?
2. Why do prefill and decode "interfere," and how does disaggregation fix it? What must be shipped between the pools?
3. What is RadixAttention and when does prefix caching pay off enormously?
4. What problem does chunked prefill solve for a mixed workload of long and short prompts?
5. Given a workload (heavy shared prefixes, or long prompts + short outputs, or CPU-only edge), pick an engine and justify it.

## Next → `10-reasoning-inference/`
