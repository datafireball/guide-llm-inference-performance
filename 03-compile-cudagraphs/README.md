# Module 3 — `torch.compile`, CUDA Graphs & Kernel Fusion

> ▶ **Work through this module in the notebook:** [`03_compile.ipynb`](03_compile.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** move to the GPU and remove *overhead* — Python dispatch and kernel-launch
latency — that sits between you and the memory-bandwidth ceiling. Raschka's Qwen3
folder: **26 → 107 tok/s** on an A100 from `torch.compile` alone (~4×).

---

## Concept

Once the KV cache removes redundant compute, decode is a storm of *tiny* kernels
(one token → small matmuls, layernorms, elementwise). At this size, the bottleneck
often isn't the math or even bandwidth — it's **overhead**: Python interpreting the
model's `forward`, and the CPU launching hundreds of tiny GPU kernels per token,
each with launch latency the GPU then waits on.

Three overlapping fixes:
- **`torch.compile`** — traces your model into a graph, then fuses many small ops
  into fewer larger kernels (via TorchInductor) and cuts Python out of the hot loop.
- **CUDA graphs** — capture the entire per-step kernel sequence once and replay it
  as a single launch, erasing per-kernel launch latency (huge for tiny decode steps).
- **Fused kernels** — hand/inductor-fused attention, RMSNorm, RoPE, SwiGLU so memory
  is read/written once, not once per op.

This is the "**overhead-bound**" regime from Horace He's *Brrrr* post: you're neither
compute- nor bandwidth-limited, you're launch-limited. Compile + graphs fix that.

## Why it's faster

Fewer, larger kernels = fewer launches, fewer round-trips to HBM for intermediates,
no Python in the loop. On small models the effect is dramatic (overhead dominates);
on huge models it shrinks (you're back to bandwidth-bound — which is where
quantization in Module 5 takes over).

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- PyTorch team, [*Accelerating Generative AI with PyTorch II: GPT, Fast*](https://pytorch.org/blog/accelerating-generative-ai-2/) — the gpt-fast writeup (compile, graphs, int4, speculative).
- [`torch.compile` docs](https://pytorch.org/docs/stable/torch.compiler.html) and [CUDA graphs in PyTorch](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/).
- Horace He, [*Making Deep Learning Go Brrrr From First Principles*](https://horace.io/brrr_intro.html) — compute/memory/overhead-bound framing.

## Explain-it-back

1. Distinguish compute-bound, bandwidth-bound, and overhead-bound. Which does `torch.compile` target?
2. Why must decode shapes be *static* for CUDA graphs, and what does that imply for KV-cache pre-allocation (Module 2)?
3. Why is the first `torch.compile` call slow, and why does that make honest benchmarking require warmup?
4. Why does compile help a 124M model far more than a 70B model in decode?

## Next → `04-flash-attention/`
