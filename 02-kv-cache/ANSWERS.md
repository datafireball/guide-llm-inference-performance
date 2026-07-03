# Module 2 — Answer Key

Measured: CPU 9.23 → **34.93 tok/s** (3.8×); 3090 133 → **138.9 tok/s**
(≈1.04×). Constants: CPU 24.5 GB/s; 3090 834 GB/s, 11.56 µs/launch.

## Explain-it-back

**1. Why is caching K/V correct, but Q pointless?**
Causal attention: position i's K and V depend only on token i's hidden state,
which depends only on tokens ≤ i — none of which change as generation
proceeds. So K_i/V_i computed once are valid forever. Q is different not
because it changes but because it's never *reused*: Q_i is consumed in the one
step that produces position i's output; later steps only need the *newest*
token's query against all cached K/V. Nothing ever asks for an old Q again.

**2. Cache size formula + Llama-3-8B.**
`bytes = 2 · layers · n_kv_heads · head_dim · seq_len · batch · dtype_bytes`.
Llama-3-8B (32 layers, 8 KV heads via GQA, head_dim 128) at 4096 fp16:
2·32·8·128·4096·2 = **536,870,912 B = 512 MiB** — for ONE sequence. Without
GQA (32 KV heads) it would be 2 GiB. This single number is why Module 6
exists.

**3. Why pre-allocation beats `torch.cat`.**
`cat` allocates a brand-new tensor and copies the entire old cache every step:
O(n) copy traffic per step → O(n²) total, plus allocator churn and memory
fragmentation. Pre-allocation writes t new positions in place — O(1) traffic —
and, critically, keeps the buffer's *address* stable, which is a hard
requirement for CUDA-graph capture (Module 3). "Just memory" hides a
copy-per-step and an address change per step.

**4. Why does the cache barely help a tiny model on a fast GPU?**
Measured: 133 → 139 tok/s on the 3090 — 4%. The recompute the cache removes
was being done *in parallel* by hardware with cycles to spare; the step time
was set by ~hundreds of kernel launches (× 11.56 µs) and Python, which the
cache does not touch. It helps most when the redundant compute is actually
expensive: on CPU (9.2 → 34.9, 3.8×), for long sequences (the waste grows
quadratically), and for big models where a full re-forward is real work.

**5. What new bottleneck does the cache introduce?**
Memory — in two ways. Bandwidth: every decode step must now *read back* the
whole cache, which grows linearly with context and eventually rivals the
weight read (at 4096 tokens Llama-3-8B reads 512 MiB of cache vs 16 GB of
weights; at 128k contexts the cache wins). Capacity: per-sequence cache is
what caps batch size in serving. Modules 5–7 are all responses to this.

## PREDICT.md — worked arithmetic

**P1. Work removed.**
Naive : cached compute ≈ 22,500 : 200 ≈ **113 : 1** token-forwards. Throughput
does NOT improve 113× — measured 3.8× on CPU, 1.04× on GPU. What doesn't
shrink: the cached step still forwards one token through the entire model
(the weight-streaming/bandwidth floor), plus the Python loop and per-step
kernel launches. You removed redundant *compute*; every other cost per step
survived intact.

**P2. What the cache costs.**
GPT-2 (12 layers, 12 heads, head_dim 64, fp32) at seq 213:
2·12·12·64·213·4 B = **15.7 MB** — trivial, which is why gpt2 never feels it.
Llama-3-8B fp16: per token 2·32·8·128·2 = **128 KB/token** (using KV heads=8);
× 4096 = **512 MiB**; × batch 64 = **32 GiB**. On an 80 GB H100 with ~16 GB of
weights, that's *half the remaining memory* for one modest batch at one modest
context — the number that motivates quantized KV, GQA/MLA, and paged
allocation.

**P3. Predictions vs measured.**
CPU cached: **34.9 tok/s** vs the 49 tok/s bandwidth ceiling from Module 1 —
71% of ceiling; decode on CPU is now genuinely close to
weight-streaming-bound, which is exactly the regime the mental model
predicts. 3090 cached: **138.9 tok/s**, i.e. 4% over naive — overhead-bound
(see Q4). Raschka's M4 ratio (27→144, 5.3×) beat our CPU ratio (3.8×): the
ratio depends on how lopsided compute-vs-bandwidth is on your chip and on
sequence length (longer generations make naive quadratically worse, inflating
the ratio). Where does the remaining cached-CPU time go? Streaming 0.5 GB of
fp32 weights per token at ~24.5 GB/s ≈ 20 ms of the 28.6 ms TPOT; the rest is
attention over the cache, layernorms, and Python. That "the model itself is
now the cost" observation is Module 3's opening line.
