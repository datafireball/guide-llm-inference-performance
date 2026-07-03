# Module 1 — The Naive Baseline

> ▶ **Work through this module in the notebook:** [`01_naive_baseline.ipynb`](01_naive_baseline.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** run a real language model with **zero inference optimizations** and
measure the floor. Every later number is relative to this one.

---

## Concept

The most naive correct way to generate autoregressively: at each step, feed the
model the **entire sequence so far** and take the logits of the last position.
This recomputes the attention keys/values for *every past token, every step* —
an O(n²) waste that no production system does, but it's the honest baseline and it
makes the KV-cache win (Module 2) obvious.

```
step 1: forward([t0 t1 t2])            -> t3     (3 positions)
step 2: forward([t0 t1 t2 t3])         -> t4     (4 positions, 3 recomputed)
step 3: forward([t0 t1 t2 t3 t4])      -> t5     (5 positions, 4 recomputed)
...
```

We run on **CPU** to feel the floor viscerally (and because at this stage the model
is tiny and the point is pedagogy, not speed).

## Why it's slow

Two reasons, both from Module 0's mental model:
1. **Redundant compute** — past tokens' K/V are recomputed every step.
2. **No batching, CPU** — one token at a time, weights streamed from RAM, no fused kernels.

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017) — the architecture.
- Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019) — the model we run.
- Raschka, *Build a LLM (From Scratch)* Ch. 4–5 + [`ch04/03_kv-cache`](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache).

## Explain-it-back

1. Exactly what work is repeated between decode step *k* and step *k+1* here?
2. Why is this O(n²) in sequence length? Which part is the n²?
3. If you moved this identical code to the 3090 with no other change, what would and wouldn't speed up?
4. What's the smallest code change that removes the redundant recompute? (That's Module 2.)

## Next → `02-kv-cache/`
