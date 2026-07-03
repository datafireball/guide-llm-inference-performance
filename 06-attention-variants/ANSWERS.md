# Module 6 — Answer Key

Measured (decode-shaped attention: q_len=1 vs a 16,384-token cache, 32 query
heads, head_dim 128, fp16; `results/attn_variants.json`):

| variant | KV read/step | ms/step | speedup |
|---|---|---|---|
| MHA (32 kv) | 256 MB | 0.324 | 1.0× |
| GQA-8 | 64 MB | 0.098 | 3.3× |
| GQA-4 | 32 MB | 0.067 | 4.8× |
| MQA (1 kv) | 8 MB | 0.047 | **6.9×** |

## Explain-it-back

**1. KV size, 32 layers · 32 q-heads · head_dim 128 @ 8192 fp16.**
`2 · 32 · n_kv · 128 · 8192 · 2 B = n_kv · 2^27 B`:
MHA (n_kv=32): **4.0 GiB**. GQA-8: **1.0 GiB**. MQA (n_kv=1): **128 MiB**.
MQA shrinks most (÷32) — but see Q2 for why nobody ships it raw anymore.

**2. Why GQA over MQA despite MQA's smaller cache?**
Quality and parallelism. Collapsing 32 K/V subspaces into one measurably
hurts perplexity/task quality (Ainslie et al. show GQA-8 ≈ MHA quality while
MQA lags); and the bandwidth returns are diminishing anyway — our bench shows
MQA is only 2.1× faster than GQA-8 (0.047 vs 0.098 ms) for a 8× smaller
cache, because fixed costs start to dominate. Bonus: with tensor parallelism,
8 KV heads shard cleanly one-per-GPU, whereas MQA's single head must be
replicated. GQA buys ~all of the win at ~none of the quality cost — hence
Llama-2/3, Mistral, Qwen.

**3. What does MLA cache, and why does it beat MQA on quality?**
MLA caches a single low-rank *latent* vector per token (DeepSeek-V2: ~576
dims vs 32 heads × 128 × 2), from which per-head K and V are reconstructed by
learned up-projections (foldable into the attention weights, so no explicit
decompression cost). Memory lands near MQA, but each head still gets its own
*distinct* K/V — reconstructed from a shared rich latent — instead of all
heads literally sharing one K/V. Diversity across heads is preserved; only
redundancy is compressed. Compression ≠ sharing.

**4. Sliding window and the asymptotics.**
Only the last W positions are cached and attended: KV memory (and per-step KV
read) go from **O(n) to O(W)** — constant in sequence length. A 100k-token
stream costs the same cache as a 4k one (Mistral: W=4096). The price is loss
of direct long-range attention (partially recovered across layers, since
depth-L receptive field is L·W), which is why it's usually interleaved with
full-attention layers.

**5. Why does a smaller KV cache boost *throughput*, not just fit?**
Twice over. Directly: decode is bandwidth-bound and every step reads the
cache — our bench is the proof (256 → 64 MB read = 3.3× faster attention).
Indirectly and bigger: serving throughput ∝ batch size, and batch size is
capped by KV memory (Module 7). Cut per-sequence cache 4× and you hold 4× the
concurrent sequences → ~4× total tok/s from the same weights read.

## PREDICT.md — worked arithmetic

**P1. Bytes read per step** = 2 · n_kv · 128 · 16384 · 2 B:
MHA **256 MB** · GQA-8 **64 MB** · MQA **8 MB**.

**P2. Time if reads dominate** (at 834 GB/s):
MHA 256 MB → **307 µs** · GQA-8 → **77 µs** · MQA → **9.6 µs**.
Measured: 324 / 98 / 47 µs. MHA matches the bandwidth model within 5% — a
256 MB read *is* the step. GQA-8 runs 21 µs over (launch overhead + q·k math
for 32 query heads + softmax don't shrink). MQA is 5× over the pure-read
prediction: at 8 MB the read takes ~10 µs and the *fixed* costs (11.56 µs
launch, the 32-head query math, the write of the output) now dominate. Hence
measured speedups 3.3× / 6.9× rather than 4× / 32× — bandwidth scaling until
the fixed floor, exactly the roofline lesson in miniature.

**P3. The capacity story.**
8 GB left for KV, 4096-token sessions of Llama-3-8B: MHA at 2 GB/session →
**4 users**; GQA-8 at 0.5 GB/session → **16 users**. Same GPU, same weights,
4× the concurrent sessions — that multiplication into revenue is why every
model since 2023 ships GQA. MLA buys the next rung: an ~MQA-sized cache
(~1.05 GB at 8192 in the bench table ≈ dozens of users) *without* MQA's
quality tax — near-MHA quality at near-MQA memory.

**After running: why must these be baked in at pretraining time?**
The K/V projections are *learned weights*; how many distinct K/V subspaces
exist is part of the function the network learned. Post-hoc surgery on head
count changes the model's math, unlike every other technique here (KV cache,
compile, flash, batching are exact rewrites; quant is a numerics
approximation of the *same* weights). The known exception proves the rule:
Ainslie et al. converted MHA checkpoints to GQA by **mean-pooling** each
group's K/V projection matrices, then *uptraining* on ~5% of the original
pretraining compute to let the model adapt — cheap, but still training.
