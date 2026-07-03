# Module 8 — Speculative & Parallel Decoding

> ▶ **Work through this module in the notebook:** [`08_speculative_decoding.ipynb`](08_speculative_decoding.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** break the "one weight-read per token" law. Speculative decoding generates
**multiple tokens per verification pass**, cutting latency ~2–3× *without changing
the output distribution*.

---

## Concept

Decode is bandwidth-bound: each step reads the whole big model to produce **one**
token. But the big model can *verify* many candidate tokens in a single forward pass
(that's just a longer sequence, which it processes in parallel — cheap, like prefill).

**Speculative decoding**:
1. A small, fast **draft model** proposes *k* tokens autoregressively (cheap).
2. The big **target model** verifies all *k* in **one** forward pass.
3. Accept the longest correct prefix (via a rejection-sampling rule that provably
   preserves the target's exact distribution); on the first mismatch, resample that
   one token from the target and continue.

If the draft is right most of the time, you get several tokens per expensive target
pass → fewer target weight-reads per token → lower latency.

```
draft (small):  proposes  t̂1 t̂2 t̂3 t̂4
target (big):   verifies  ✓  ✓  ✗          -> accept t1 t2, resample t3, discard t4
                one target forward pass yielded 3 tokens instead of 1
```

**Variants that remove the separate draft model:**
- **Medusa** — add extra decoding *heads* to the target model that predict several
  future tokens in parallel; verify with a tree.
- **EAGLE** — a lightweight autoregressive head over the target's *features* (more
  accurate drafts than Medusa) → higher acceptance, bigger speedup.
- **Lookahead / self-speculative / n-gram** — draft from the model's own history / Jacobi iterations, no extra weights.

## Why it's faster

It converts the memory-bound decode (1 token / weight-read) into a partly
compute-bound verify (k tokens / weight-read). Speedup ≈ acceptance-rate × k, minus
draft cost. It's a **pure latency win with identical outputs** — no quality tradeoff
(unlike quantization). It does *not* raise max throughput of a saturated batched
server (that's already compute-bound), so it shines at low/medium load.

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Leviathan, Kalman, Matias, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) (Google, ICML 2023).
- Chen et al., [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) (DeepMind, 2023).
- Cai et al., [*Medusa*](https://arxiv.org/abs/2401.10774) (2024) + [repo](https://github.com/FasterDecoding/Medusa).
- Li et al., [*EAGLE*](https://arxiv.org/abs/2401.15077) (2024) + [repo](https://github.com/SafeAILab/EAGLE).
- vLLM [speculative decoding docs](https://docs.vllm.ai/en/latest/features/spec_decode.html).

## Explain-it-back

1. Why can the target model verify *k* draft tokens in one pass, and why is that pass cheap relative to *k* separate decode steps?
2. Sketch the rejection-sampling acceptance rule — why does speculative decoding preserve the target's *exact* output distribution?
3. What determines the speedup, and what makes a *good* draft model (the tension between draft quality and draft cost)?
4. How do Medusa and EAGLE avoid needing a separate draft model, and how do they differ?
5. Why does speculative decoding help latency at low load but not the peak throughput of a compute-saturated batched server?

## Next → `09-serving-distributed/`
