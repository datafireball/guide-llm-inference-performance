# Module 1a — Answer Key

## Explain-it-back

**1. Why is temperature applied to logits rather than probabilities?**
softmax(z/T) equals p^(1/T) renormalized — a clean power-law reshaping with
the right limits (T→0 → argmax, T→∞ → uniform), and it composes with the
other logit-space filters. Dividing *probabilities* by T is a no-op after
renormalization (softmax already normalizes away any constant factor), and
any other prob-space hack loses the guarantee that relative order and the
support are preserved. Logit space is where "confidence" is linear.

**2. Top-p, p=0.9.**
- 95%-confident model: the top token alone has cumulative prob 0.95 ≥ 0.9, and
  the crossing token is kept → **1 token** survives.
- Flat over 1000 tokens (0.1% each): you need 900 tokens to accumulate 0.9 →
  **~900 survive**. That adaptivity — narrow when confident, wide when not —
  is exactly what fixed top-k cannot do.

**3. Why is min-p more graceful than top-k?**
min-p's cutoff is `p × max_prob`, so it scales with the model's own
confidence. Confident model (max_prob 0.9, p=0.1): threshold 0.09 → only
serious contenders survive. Uncertain model (max_prob 0.05): threshold 0.005 →
dozens of plausible tokens stay alive. top-k applies the same fixed k to both
cases: when confident it keeps k−1 junk tokens; when uncertain it beheads a
legitimately flat distribution at an arbitrary rank.

**4. Avoiding the full 50k sort in production kernels.**
(a) *Filter first, sort tiny*: a single max+threshold pass (or a fused top-k
selection using warp-level reductions / radix select) prunes the vocab to a
few hundred candidates; only those get sorted for the cumsum. (b) *Sort-free
thresholding*: binary-search the probability cutoff t such that the mass of
{p_i ≥ t} ≈ p using bucketed histogram counts — no ordering ever
materializes; vLLM/FlashInfer-style fused sampling kernels work this way, and
the Gumbel-max trick similarly samples without sorting.

**5. Two things that break bit-identical argmax between two runs.**
(a) Nondeterministic or shape-dependent kernels: reductions whose
accumulation order changes (atomics, split-K matmuls, cuBLAS algorithm
selection varying with batch size) shift logits by ~1 ulp — enough to flip a
near-tie. This is exactly why a KV-cached run vs a recompute run, or a
batched vs unbatched verify pass, can argmax-diverge. (b) Different numerics
paths: fp16 vs fp32 accumulation, different attention backend (math vs
flash), a padded cache changing tensor shapes, or tie-breaking on exactly
equal logits. Speculative decoding (Module 8) must control for all of these
to keep its exactness guarantee.
