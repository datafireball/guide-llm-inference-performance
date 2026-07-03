# Module 4a — Triton: Write the Kernel Yourself

**Goal:** cross the line that separates users of fast kernels from people who
can build them. You'll write a fused softmax, then the actual FlashAttention
forward pass — tiling plus online softmax — and verify it against SDPA on
your own GPU. After this module, Module 4 is no longer a black box you
benchmark; it's an algorithm you've implemented.

---

## Concept

Triton programs are **block programs**: each program instance owns a tile of
the output, loads its inputs from HBM into SRAM explicitly (`tl.load`),
computes with them while they're hot, and writes once (`tl.store`). The
entire art of kernel writing at this level is: *touch HBM as few times as
possible*.

Three rungs, one idea each:

| Kernel | Idea | Payoff you'll measure |
|---|---|---|
| vector add | the programming model (grid, blocks, masks) | — |
| fused softmax | **fusion**: 5 eager kernels → 1, one HBM round-trip | ~4-5× on wide rows |
| flash forward | **tiling + online softmax**: the [N,N] matrix never exists | O(N) memory; long ctx just works |

The online softmax is four lines of state math (running max `m`, running
denominator `l`, rescale factor `alpha = exp(m_old - m_new)`), and deriving
them yourself — softmax computed in chunks where a later chunk may raise the
max — is the highest-value 30 minutes in this curriculum.

## Run it

```bash
uv run pytest 04a-triton/test_triton.py -q       # gates for YOUR kernels
REF=1 uv run pytest 04a-triton/test_triton.py -q # same gates, reference kernels
uv run python 04a-triton/bench.py                # your kernels vs torch/SDPA
```

## Original sources

- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) — 01 (add), 02 (softmax), 06 (fused attention); ours are simplified versions of these.
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) §3.1 — the online-softmax derivation you just reproduced.
- Milakov & Gimelshein, [*Online normalizer calculation for softmax*](https://arxiv.org/abs/1805.02867) (2018) — the trick predates FA.
- [FA2](https://arxiv.org/abs/2307.08691) — read §3 after implementing; you'll recognize every optimization as a delta from YOUR kernel.

## Explain-it-back

1. Derive the online-softmax update from scratch on paper: given softmax
   state (m, l, acc) over chunk A, absorb chunk B. Where does `alpha`
   multiply and why does it apply to *both* `acc` and `l`?
2. Why does the fused softmax read HBM once while eager PyTorch softmax
   reads/writes ~4×? Count the round-trips op by op.
3. Your flash kernel keeps `acc` in fp32 while inputs are fp16. What breaks
   if you accumulate in fp16, and why do all production kernels pay the
   register cost?
4. BLOCK_M/BLOCK_N are 64. What are the trade-offs pushing them up (fewer
   HBM touches per element) vs down (SRAM/register pressure, occupancy)?
5. Why is *decode* attention (q_len=1) a poor fit for this kernel shape, and
   what do engines use instead? (Hint: Module 7's gather; FlashDecoding
   splits the KV dimension.)

## Next → `05-quantization/`
