# Module 4 — FlashAttention & IO-Aware Attention

> ▶ **Work through this module in the notebook:** [`04_flash_attention.ipynb`](04_flash_attention.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** make the attention operation itself memory-efficient. Biggest wins in
**prefill** and **long context**, where the naive attention matrix blows up memory
bandwidth and capacity.

---

## Concept

Standard attention computes `S = QKᵀ` (an `n×n` matrix), softmaxes it, then
`S·V`. For sequence length *n*, that `n×n` matrix is materialized in HBM — O(n²)
memory *traffic*, and O(n²) memory *footprint*. For long prompts this dominates.

**FlashAttention** never materializes the full `n×n` matrix. It **tiles** Q, K, V
into blocks that fit in fast on-chip SRAM, and computes softmax **online**
(streaming, using the running-max trick for numerical stability) so it only ever
keeps small tiles in SRAM. Result: attention becomes **O(n) HBM traffic** instead
of O(n²), exact (not approximate), and much faster — it's *IO-aware*, optimizing
for memory movement, not FLOPs.

```
naive:  Q,K,V --> [n x n scores in HBM] --> softmax --> [n x n] --> out   (O(n^2) HBM)
flash:  stream K,V tiles through SRAM, keep running softmax stats         (O(n) HBM, no n x n ever)
```

## Why it's faster

Same reason as everything else: **fewer bytes moved**. It removes the quadratic HBM
traffic of the score matrix and enables much longer contexts without OOM. FA-2
improved parallelism/work-partitioning; FA-3 exploits Hopper (H100) async + FP8.

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Dao, Fu, Ermon, Rudra, Ré, [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135) (NeurIPS 2022).
- Dao, [*FlashAttention-2*](https://arxiv.org/abs/2307.08691) (2023) — better parallelism/work partitioning.
- Shah et al., [*FlashAttention-3*](https://arxiv.org/abs/2407.08608) (2024) — Hopper async + FP8.
- Repo: [`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention). PyTorch [SDPA docs](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
- Related memory-efficient attention: Rabe & Staats, [*Self-attention Does Not Need O(n²) Memory*](https://arxiv.org/abs/2112.05682) (2021).

## Explain-it-back

1. FlashAttention is *exact*, not an approximation — how does it get O(n) HBM traffic without dropping any attention weights?
2. What is the "online softmax" running-max trick and why is it needed for numerical stability?
3. Why does FlashAttention help prefill and long context far more than short-prompt single-token decode?
4. What does "IO-aware" mean, and why is optimizing for HBM traffic (not FLOPs) the right target here?

## Next → `05-quantization/`
