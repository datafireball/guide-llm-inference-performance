# Module 0 — Foundations, Setup & the Mental Model

> ▶ **Work through this module in the notebook:** [`00_foundations.ipynb`](00_foundations.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** get the environment running, learn the *vocabulary and physics* of LLM
inference, and understand the one idea that explains why every later technique
works. No optimizations yet — this is the lens you'll view all of them through.

---

## Setup

```bash
bash 00-foundations/setup.sh          # uv env + clone Raschka/gpt-fast into external/
uv run python -m bench.harness        # harness self-test (fake backend, no model)
```

This clones into `external/` (git-ignored):
- [`rasbt/LLMs-from-scratch`](https://github.com/rasbt/LLMs-from-scratch) — the book code + bonus materials (our spine)
- [`rasbt/reasoning-from-scratch`](https://github.com/rasbt/reasoning-from-scratch) — inference-time scaling (Module 10)
- [`pytorch-labs/gpt-fast`](https://github.com/pytorch-labs/gpt-fast) — the "how fast can plain PyTorch go" reference (Module 3)

---

## Concept: how autoregressive generation actually runs

A decoder-only LLM generates text in **two phases**:

1. **Prefill** — the whole prompt (say 500 tokens) goes through the model *in
   parallel*, in one forward pass. This produces the first new token and, if you
   cache, the K/V tensors for every prompt position. Prefill is **compute-bound**:
   big matmuls, GPU well-utilized. It sets your **TTFT** (time to first token).

2. **Decode** — every subsequent token requires a *full forward pass* of the model,
   but with a sequence length of **just one new token**. You do this once per output
   token, sequentially. Decode is **memory-bandwidth-bound**: the matmuls are tiny
   (batch×1 × weights), so the GPU spends most of its time *reading the model
   weights out of HBM*, not computing. This sets your **TPOT** (time per output token).

### Why this is the whole game

At batch size 1, generating one token means streaming *all* the model's weights
from HBM once. A 7B model in fp16 is ~14 GB. An RTX 3090 has ~936 GB/s of
bandwidth. So a hard ceiling is roughly:

```
max tok/s  ≈  memory_bandwidth / model_size_in_bytes
           ≈  936 GB/s / 14 GB  ≈  ~66 tok/s      (before any overhead)
```

You are **not** compute-limited during decode — you're limited by how fast you can
*read the weights*. This single fact explains the entire curriculum:

| Technique | How it moves fewer bytes per token |
|---|---|
| **KV cache** (M2) | stop *recomputing* past tokens' K/V every step |
| **Quantization** (M5) | make the weights *smaller* (14 GB → 3.5 GB) → higher ceiling |
| **GQA / MLA** (M6) | shrink the *KV cache* you must read back |
| **Batching / PagedAttention** (M7) | amortize one weight-read across *many* sequences |
| **Speculative decoding** (M8) | verify *several* tokens per weight-read |
| **`torch.compile` / fusion** (M3) | remove Python + kernel-launch overhead near the ceiling |
| **FlashAttention** (M4) | make *prefill* (and long context) IO-efficient |

Keep the roofline picture in your head: **arithmetic intensity** (FLOPs per byte)
is low in decode, high in prefill. Batching raises arithmetic intensity — that's
literally why it wins.

---

## The metrics (what `bench/harness.py` reports)

| Metric | Definition | You care because |
|---|---|---|
| `throughput_tok_s` | decode tokens ÷ decode seconds | the headline single-stream speed |
| `ttft_ms` | time to first token | interactivity / prefill cost |
| `tpot_ms` | mean inter-token latency | perceived streaming smoothness |
| `total_tok_s` | all new tokens ÷ total wall time | what batching optimizes (serving) |
| `peak_mem_mb` | peak GPU allocation | fits-in-VRAM? KV budget? |

Every module calls `benchmark_generate(...)` + `log_result(...)`, so `results/progression.csv`
accumulates a comparable row per technique. `uv run python -m bench.plot` draws the chart.

---

## Read / watch

- **Pope et al. (2022), [*Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102)** — the definitive mental model (prefill vs decode, roofline, memory vs compute bound, the arithmetic that governs it all). Read §2–3.
- Raschka book **Ch. 2–4** (or repo `ch02`–`ch04`) — tokenization, attention, the GPT forward pass, if you need the transformer refresher.
- Kipp/HF, [*A guide to LLM inference and performance*](https://www.baseten.co/blog/llm-transformer-inference-guide/) — an accessible tour of TTFT/TPOT/throughput tradeoffs.
- Horace He, [*Making Deep Learning Go Brrrr From First Principles*](https://horace.io/brrr_intro.html) — compute vs memory vs overhead bound, the intuition behind Module 3.

---

## Explain-it-back (knowledge check)

1. Why is decode memory-bandwidth-bound but prefill compute-bound?
2. A 13B model in fp16 on a 2 TB/s H100 — estimate the batch-1 decode tok/s ceiling. What changes it?
3. Which is larger for a long prompt, TTFT or a single TPOT? Why?
4. Why does *batching* improve throughput but not single-stream latency?
5. Name the byte-count each of KV cache, quantization, and GQA reduces.

---

## Next

`01-naive-baseline/` — run a model with **none** of this, on CPU, and measure the floor.
