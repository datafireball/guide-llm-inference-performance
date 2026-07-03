# Module 4a — Answer Key

## Explain-it-back

**1. Derive the online-softmax update.**
State over chunk A: m_A = max(A), l_A = Σ_{x∈A} exp(x − m_A), acc_A =
Σ exp(x − m_A)·v_x. Absorb chunk B: the true max is m_new = max(m_A, max(B)).
Every stored term used the *wrong* reference m_A; since
exp(x − m_new) = exp(x − m_A)·exp(m_A − m_new), multiplying the stored sums by
α = exp(m_A − m_new) converts them all at once:
l ← α·l_A + Σ_{x∈B} exp(x − m_new), acc ← α·acc_A + Σ_{x∈B} exp(x − m_new)·v_x.
α must hit **both** acc and l because they are the numerator and denominator
of the same softmax — both are sums of exp(x − m) terms; rescale one and not
the other and the final acc/l is off by exactly α. m ← m_new, recurse. The
final output acc/l is bit-for-bit the math of full softmax, computed in
chunks.

**2. Count the HBM round-trips of eager softmax.**
Eager (unfused): `max` reads x (1R); `x - max` reads x, writes t1 (1R+1W);
`exp` reads t1, writes t2 (1R+1W); `sum` reads t2 (1R); `div` reads t2,
writes out (1R+1W) — ~5 reads + 3 writes of the full tensor = 8 traversals.
The fused kernel loads the row into SRAM once, does max/sub/exp/sum/div on
registers, stores once = **2 traversals**. On a bandwidth-bound op that's the
whole ~4× speedup; the FLOPs are identical.

**3. Why must `acc` be fp32 when inputs are fp16?**
`acc` and `l` accumulate up to N (=16k+) terms, each already rounded, and get
repeatedly multiplied by α ≤ 1. fp16 has a 10-bit mantissa (~3 decimal
digits) and max 65504: long sums lose small contributions entirely once the
running value is ~2000× larger (swamping), α-rescaling compounds the rounding
each tile, and l can overflow outright. Result: visible error or NaNs at
exactly the long contexts flash exists for. All production kernels accumulate
in fp32 registers and cast only at the final store — the register cost is the
price of a correct denominator.

**4. BLOCK_M/BLOCK_N = 64 — the trade-offs.**
Bigger blocks: each K/V tile loaded from HBM is reused across more query rows
(fewer HBM touches per output element), and bigger `tl.dot` shapes feed
tensor cores more efficiently. Smaller blocks: SRAM and register pressure —
the q tile, k/v tiles, the [M,N] qk tile, and the fp32 acc must all fit
on-chip; blow the budget and occupancy collapses (fewer resident warps to
hide memory latency) or the compiler spills registers to local memory, which
is worse than the HBM traffic you saved. 64×64 with d=64 sits near the sweet
spot on Ampere; the right answer is always empirical (that's why production
kernels autotune it).

**5. Why is decode (q_len=1) a poor fit, and what do engines use?**
This kernel parallelizes over BLOCK_M=64 query rows per program; with one
query row, 63/64 of each tile is padding and the grid has only `heads`
programs — nowhere near enough parallelism to fill 82 SMs, and `tl.dot` wants
≥16-row tiles anyway. Decode attention is a *reduction over KV length*, not a
matmul. Engines use FlashDecoding-style split-KV: partition the K/V sequence
into chunks, compute partial (m, l, acc) per chunk **in parallel**, then merge
the partials with the same online-softmax algebra from Q1. Add Module 7's
paged KV and the load becomes a gather over block tables — vLLM's
paged-attention kernel is exactly these two ideas fused.
