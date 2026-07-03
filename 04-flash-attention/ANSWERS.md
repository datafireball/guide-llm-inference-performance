# Module 4 — Answer Key

Measured on the 3090 (kernel microbench, batch 8 · 16 heads · head_dim 64,
fp16, causal): at n=4096, **MATH 147 ms / 19.2 GB peak** vs **FLASH 4.6 ms /
266 MB** — 32× faster, 72× less memory; at n=8192 MATH OOMs on 24 GB.
Model-level (gpt2, 512-token prompt): eager 111.9 → sdpa 126.6 tok/s.

## Explain-it-back

**1. Exact with O(n) HBM traffic — how?**
FlashAttention computes the *same* sums, just in a different order. It tiles
K/V into blocks, streams them through SRAM, and for each query row maintains
three running statistics: max `m`, denominator `l`, and the unnormalized
output `acc`. When a new tile arrives, previously accumulated terms are
rescaled by `exp(m_old − m_new)` — algebraically identical to having known
the final max from the start. Every attention weight is fully accounted for;
none are dropped or approximated. The [n,n] matrix still *exists
mathematically*, it just never exists *in HBM*: only q/k/v are read (once)
and o written (once) → O(n·d) traffic instead of O(n²).

**2. The online-softmax running-max trick, and why it's needed.**
softmax must subtract the row max before exponentiating: exp(89) already
overflows fp32, and attention logits routinely exceed that. But a streaming
kernel doesn't know the row max until the last tile. Solution: use the best
max *so far*. Maintain (m, l, acc) over the tiles seen; when tile B raises
the max to m_new, multiply l and acc by α = exp(m_old − m_new) — every stored
term exp(x − m_old) becomes exp(x − m_new), as if m_new had been used all
along. Stability and streaming coexist because softmax is shift-invariant.

**3. Why prefill/long-context, not short-prompt decode?**
The quadratic term needs a big n on the *query* side to matter. Prefill at
n=4096 materializes (or with flash, avoids) a 4096×4096 matrix per head — our
measured 147 → 4.6 ms. Decode has q_len=1: the "score matrix" is a 1×n
vector, kilobytes, and the step's bytes are dominated by the *weight* read
(0.25–16 GB), which flash doesn't touch. Hence gpt2 end-to-end moved only
112 → 127 tok/s while the kernel microbench moved 32×.

**4. What does "IO-aware" mean, and why is HBM traffic the right target?**
It means the algorithm is designed around the memory hierarchy — minimizing
HBM↔SRAM movement — rather than FLOP count (flash does slightly *more* FLOPs
than naive attention, re-scaling and re-exponentiating). Right target because
attention at long n is bandwidth-bound: the [n,n] matrix costs ~4·n² bytes of
traffic against 2·n·d·3 for the inputs; at n=4096, d=64 that's ~85× more
bytes than the useful data. Time follows bytes, not FLOPs, on this side of
the roofline.

## PREDICT.md — worked arithmetic

**P1. Score-matrix bytes** (batch 8 · 16 heads · fp16, one [n,n] per head):
- n=2048: 8·16 · 2048² · 2 B = **1.07 GB** for one materialization.
- n=8192: 16× larger = **17.2 GB** per copy. The MATH backend holds
  scores + softmax output (plus workspace) → ≥2 copies ≈ 34 GB → **cannot
  survive on 24 GB** — and indeed the 8192 MATH row OOMs. Cross-check at
  n=4096: one copy is 4.3 GB; measured MATH peak 19.2 GB ≈ 4.5 copies
  (scores, masked scores, softmax, backward-safe buffers).

**P2. Traffic ratio at n=4096, d=64.**
Materialized path moves ~4 copies of the [n,n] matrix (write S, read S,
write P, read P) ≈ 4·n²·2 B per head vs flash's ~4 tensors of n·d·2 B:
ratio ≈ n/d ≈ **~64× (order of magnitude: tens)**. Measured *time* ratio:
147/4.6 ≈ **32×** — same order but not equal, because the MATH path's big
GEMMs run at high tensor-core efficiency (its compute isn't free), while
flash pays extra exp/rescale math; time tracks bytes only to first order.

**P3. Model-level reality check.**
Eager → sdpa on gpt2 with a 512-token prompt moved end-to-end throughput just
112 → 127 tok/s (+13%): the 512-token attention is touched once in prefill,
then 200 decode steps attend with q_len=1 where attention is a few percent of
the step. The kernel bench isolates the O(n²) op; the model bench dilutes it
with 12 layers of matmuls and overhead. The two knobs that make flash matter
end-to-end: **context length** (n² grows; 16k+ prompts make attention
dominant) and **batch × prefill-heavy workloads** (many long prompts, e.g.
RAG/summarization, where TTFT ≈ prefill ≈ attention-heavy).
