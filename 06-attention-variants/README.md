# Module 6 — Attention Architectures that Shrink the KV Cache

> ▶ **Work through this module in the notebook:** [`06_attention_variants.ipynb`](06_attention_variants.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** attack the *other* big byte source. Module 2's KV cache removed redundant
compute but created a memory beast that must be read back every step and grows with
context and batch. These architectural variants shrink it — the reason every modern
model (Llama-3, Mistral, Qwen3, DeepSeek) uses one.

---

## Concept

Recall the KV cache size:
`2 · layers · n_kv_heads · head_dim · seq_len · batch · dtype_bytes`.

The lever is **`n_kv_heads`** — how many distinct K/V projections you keep — and how
much of the sequence you keep. The progression:

| Variant | Idea | KV cache vs MHA |
|---|---|---|
| **MHA** (baseline) | every query head has its own K/V head | 1× |
| **MQA** | *all* query heads share **one** K/V head | ÷ n_heads (aggressive) |
| **GQA** | query heads share K/V in **groups** (e.g. 8 groups) | ÷ group size (the sweet spot) |
| **MLA** | compress K/V into a **low-rank latent**, cache the latent | large ↓, better quality than MQA |
| **Sliding-window** | only attend to / cache the last **W** tokens | O(W) not O(n) |
| **Cross-layer KV sharing** | share KV across *layers* | ÷ sharing factor |

GQA is the modern default (Llama-2/3, Mistral). MLA is DeepSeek's innovation.
Sliding-window (Mistral, Longformer) bounds memory for long context. These often
**combine** (e.g. GQA + sliding window).

## Why it's faster

Smaller KV cache = fewer bytes read per decode step (decode is bandwidth-bound) *and*
more room for larger batch/longer context (which Module 7 turns into throughput).
It also directly enables long-context serving that would otherwise OOM.

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Shazeer, [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150) (MQA, 2019).
- Ainslie et al., [*GQA: Training Generalized Multi-Query Transformer Models*](https://arxiv.org/abs/2305.13245) (2023).
- DeepSeek-AI, [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434) (2024) — Multi-Head Latent Attention (MLA).
- Beltagy et al., [*Longformer*](https://arxiv.org/abs/2004.05150) (2020) & Mistral 7B — sliding-window attention.
- Raschka [`ch04/05_mla`](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/05_mla) and the Ch. 4 attention-alternatives sections (GQA, sliding window, cross-layer KV sharing).

## Explain-it-back

1. Derive the KV cache size for MHA vs GQA-8 vs MQA for a 32-layer, 32-query-head, head_dim-128 model at 8192 tokens, fp16. Which shrinks most?
2. Why is GQA usually preferred over MQA despite MQA's smaller cache?
3. What does MLA cache instead of raw K/V, and why does that beat MQA on quality at similar memory?
4. How does sliding-window attention change the *asymptotics* of KV memory vs sequence length?
5. Why does shrinking the KV cache indirectly boost *throughput* (not just fit)?

## Next → `07-batching-paged-vllm/`
