# Module 0 — Answer Key

Machine constants used throughout (measured, `results/machine.json`): RTX 3090
**834 GB/s** achieved bandwidth, **67.4 TFLOP/s** fp16 matmul, **11.56 µs**
kernel-launch overhead; CPU **24.5 GB/s**.

## Explain-it-back

**1. Why is decode memory-bandwidth-bound but prefill compute-bound?**
The dividing line is arithmetic intensity (FLOPs per byte moved). In decode at
batch 1, every matmul is matrix×vector: each weight is read from HBM once and
used for ~2 FLOPs → intensity ≈ 2 FLOP/byte. The 3090's balance point is
67.4 TFLOP/s ÷ 834 GB/s ≈ **81 FLOP/byte** — decode sits ~40× below it, so the
ALUs idle while HBM streams weights. In prefill, the same weight read is shared
by all *n* prompt positions → intensity ≈ 2n FLOP/byte; for any prompt longer
than ~40–80 tokens you cross the balance point and the tensor cores, not the
memory bus, set the time.

**2. 13B fp16 on a 2 TB/s H100 — batch-1 decode ceiling?**
Weights = 13e9 × 2 B = 26 GB. One token requires streaming them once:
ceiling ≈ 2000 GB/s ÷ 26 GB ≈ **77 tok/s**. What moves it: fewer bytes per
token (int8 → 154, int4 → 308 tok/s), more tokens per weight-read (batching,
speculative decoding), or extra bytes you forgot (a long KV cache adds to the
26 GB, pushing the ceiling *down*). Achieved bandwidth is also ~85–90% of
spec, so shave ~10% off any of these.

**3. Long prompt: TTFT vs a single TPOT?**
TTFT — it contains the whole prefill. Prefill does ~2·P·n_prompt FLOPs
(compute-bound), one decode step moves ~2·P bytes (bandwidth-bound). The
crossover is at n_prompt ≈ hardware balance (~81 tokens on the 3090), so a
512-token prompt costs several TPOTs' worth of time in one gulp: our Module 4
run shows TTFT 11.7 ms vs TPOT 8.9 ms even for tiny gpt2, and the gap widens
linearly with prompt length and model efficiency.

**4. Why does batching raise throughput but not single-stream latency?**
One decode step reads the weights once whether 1 or 32 sequences ride along —
the matvec becomes a thin matmul whose extra FLOPs are almost free below the
balance point. So tokens/second across the fleet scales ~linearly with B
(arithmetic intensity rises from 2 to 2B FLOP/byte). But each individual
sequence still needs one full forward pass per token of its own, so its
inter-token latency is unchanged (slightly worse once B is big enough to go
compute-bound). Batching amortizes; it does not accelerate any one stream.

**5. The byte-count each technique reduces.**
- **KV cache**: the *recomputation* traffic — without it, every step re-runs
  the forward for all past tokens, re-generating (and re-reading/writing) all
  their activations and K/V. The cache trades that for one small append + read.
- **Quantization**: the *weight* bytes streamed per token (fp16 → int8 → int4
  is 2–4× fewer).
- **GQA**: the *KV-cache* bytes read back per decode step (and held in VRAM) —
  divided by n_q_heads / n_kv_heads.
