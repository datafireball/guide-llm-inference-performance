# Module 2 — The KV Cache

> ▶ **Work through this module in the notebook:** [`02_kv_cache.ipynb`](02_kv_cache.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** implement the single most important inference optimization and measure
the ~5× jump. This is *the* technique — every serving system is built around it.

---

## Concept

In Module 1 we recomputed every past token's key and value at every step. But those
K/V vectors **never change** once computed (causal attention: token *i* only attends
to ≤ *i*). So **cache them**. Then each decode step only:

1. Runs the model on the **single new token** (seq length 1, not n).
2. Computes that token's Q/K/V.
3. **Appends** its K/V to the cache and attends over the whole cache.

```
prefill: forward([t0 t1 t2])  -> t3,  cache K/V for positions 0..2
step 2 : forward([t3])        -> t4,  append K/V[3], attend over 0..3
step 3 : forward([t4])        -> t5,  append K/V[4], attend over 0..4
```

Compute per step drops from O(n) to O(1) for the new token (attention is still O(n)
over the cache, but that's a cheap dot-product, not a re-forward of the whole model).

## Why it's faster

You stop redoing work. Per Module 0's roofline: decode was already bandwidth-bound;
the KV cache removes the *redundant compute* that made the naive loop even worse than
the bandwidth floor. The trade-off: **memory**. The cache is
`2 · layers · heads · head_dim · seq_len · batch · dtype_bytes` — and reading it back
each step becomes the next bottleneck (→ Modules 5–6 shrink it).

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Raschka, [*Understanding and Coding the KV Cache in LLMs from Scratch*](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) (2025-06-17) — the definitive from-scratch walkthrough.
- Repo: [`ch04/03_kv-cache`](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache).
- Pope et al., [*Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102) (2022) — formalizes the cache and its memory cost.
- The idea traces to cached decoding in Transformer-XL / the original seq2seq decoding literature; it's now universal (every `model.generate` uses it).

## Explain-it-back

1. Why is it *correct* to cache K/V but not Q? What property of causal attention allows it?
2. Write the KV cache size formula and compute it for Llama-3-8B (32 layers, 8 KV heads, head_dim 128) at 4096 tokens, fp16. (This is why Module 6 exists.)
3. Why does pre-allocation beat `torch.cat` even though both are "just memory"?
4. On a *tiny* model on a fast GPU the KV cache barely helps — why? When does it help most?
5. What new bottleneck does the KV cache *introduce* once compute redundancy is gone?

## Next → `03-compile-cudagraphs/`
