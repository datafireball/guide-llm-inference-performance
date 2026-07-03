# Capstone — The Progression Dashboard

> ▶ **Work through this module in the notebook:** [`capstone.ipynb`](capstone.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** produce the one artifact that tells the whole story: a chart of tokens/sec
(and TTFT, and memory) across every technique you ran, in curriculum order, so the
"naive → optimized" climb is visible at a glance. If you can build this chart *and*
narrate every bar, you're the expert you set out to become.

---

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## The narrative you should be able to give

Walk the bars and, for each, say **what changed, why it got faster, and what new
bottleneck it exposed** (that the next bar attacks):

1. **naive (CPU)** — the floor; O(n²) recompute, no batching.
2. **KV cache** — stop recomputing past K/V (~5×); exposes KV *memory* as the new cost.
3. **compile / CUDA graphs** — kill Python + launch overhead (~4× on small models); back to bandwidth-bound.
4. **FlashAttention** — O(n) attention IO; unlocks long context / faster prefill.
5. **quantization** — smaller weights → higher bandwidth ceiling + room for batch.
6. **GQA / MLA / SWA** — shrink the KV cache you read back every step (see the 4–32× memory table).
7. **continuous batching + PagedAttention** — amortize weight-reads across many streams (10–24× *throughput*).
8. **speculative decoding** — multiple tokens per weight-read (~2–3× *latency*), identical outputs.
9. **distributed / disaggregation** — scale past one GPU; separate prefill from decode.
10. **inference-time scaling** — spend the cheapened tokens on *reasoning quality*.

## Reproduce the reference numbers

Cross-check your local run against Raschka's published tables (see root `README.md`):
- KV cache on CPU: ~27 → ~144 → ~166 tok/s (naive → cache → optimized).
- A100 Qwen3: 26 → 107 (compile) → 351 (batched size-8).

You won't match exact numbers (different hardware/model), but the **shape** —
monotonic-ish climb, each technique compounding — should reproduce. If a bar is
*lower* than expected (e.g. compile on a tiny model, or KV cache on GPU for gpt2),
that's a *feature*: it teaches when a technique does and doesn't pay off (small model
→ overhead-bound, not bandwidth-bound). Note those in your own writeup.

## Final self-check (the exam)

- Give the one-sentence mechanism for all 10 techniques from memory.
- For any two, explain which bottleneck each targets and whether they compose.
- Given a scenario (long-context RAG on 1×3090; high-QPS chat on 8×H100; CPU-only
  edge; a reasoning agent), design the inference stack and justify every choice.
- Point to the original paper/repo for each technique without looking.

If you can do all four, the curriculum has done its job.
