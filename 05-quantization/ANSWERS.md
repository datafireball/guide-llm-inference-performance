# Module 5 — Answer Key

Measured (gpt2-large, 774M, bnb weight-only, kv-cache decode on the 3090):
**fp16 46.6 tok/s / 1509 MB · int8 11.3 tok/s / 837 MB · nf4 29.9 tok/s /
566 MB**. Yes — int8 is 4× *slower* than fp16 here. That's the module's
lesson, not a bug.

## Explain-it-back

**1. Why does weight-only int4 help decode but not prefill?**
Decode is bandwidth-bound: tok/s ≈ BW / weight_bytes, so 4× fewer bytes ≈ up
to 4× more tokens — the FLOPs were never the limit. Prefill is compute-bound:
weight-only quant still *computes* in fp16 (weights are dequantized before or
inside the GEMM), so tensor-core throughput is unchanged and you've added
dequant work. To speed up compute you must quantize the *math* — activations
too (W8A8/FP8) — so the GEMM itself runs on faster int8/fp8 tensor cores.

**2. The outlier problem, three treatments.**
A handful of hidden channels carry activations 10–100× larger than the rest;
naive int8 scales the whole tensor by them and crushes everyone else's
precision (exactly what `test_per_row_beats_per_tensor` demonstrates: one 60×
row costs the others 44× more error under a global scale). LLM.int8():
*decompose* — route the ~0.1% outlier channels through a small fp16 matmul,
int8 for the rest (accurate, but two kernels + mixed layout = the slowness we
measured). AWQ: *rescale offline* — per-channel scales shrink activations and
grow the salient weight channels before 4-bit rounding, protecting the ~1%
weights that matter, zero runtime branching. SmoothQuant: *migrate* — divide
activations by s, multiply weights by s so both land in int8 range and the
whole GEMM runs W8A8 on int8 tensor cores.

**3. GPTQ vs AWQ in one sentence each.**
GPTQ minimizes each layer's *output* reconstruction error, using second-order
(Hessian) information from calibration data to round weights column-by-column
while compensating remaining weights for each rounding error. AWQ observes
that ~1% of weight channels (those meeting large activations) carry the
quality, and protects them via activation-aware per-channel scaling — no
Hessian, no weight updates, just scales chosen so rounding hurts least.

**4. Why can quantization beat its own byte ratio once batching enters?**
The bytes freed are VRAM: gpt2-large went 1509 → 566 MB (nf4); a 7B model
goes 14 → 3.5 GB. That reclaimed memory holds more KV cache → more concurrent
sequences → higher arithmetic intensity (Module 7). Throughput then scales
with the *batch* the memory allows, not just the 2–4× byte ratio — a capacity
win that compounds into a throughput win.

**5. When GGUF/llama.cpp over GPTQ+vLLM?**
CPU-only or consumer/edge hardware, Apple silicon, single-user local
inference, tiny deployment footprint, or when you need 2–6-bit k-quants that
degrade gracefully on machines with no tensor cores. GPTQ/AWQ + vLLM is the
answer when you have a datacenter GPU and care about batched serving
throughput behind an API.

## PREDICT.md — worked arithmetic

**P1. Memory.** fp16 1.55 GB → int8 ≈ **0.77 GB**, nf4 ≈ **0.39 GB** of
weight bytes. Measured peaks: 1509 → 837 → 566 MB — ratios 1.8× and 2.7×, not
2× and 4×, because not everything shrinks: bnb keeps some modules (lm_head /
embeddings, norms) in fp16, nf4 stores per-block scales (~0.5 bit/weight
overhead), and activations + KV cache + CUDA context are constant.

**P2. The trap.**
Pure-bandwidth prediction for int8: 48 × 2 ≈ **96 tok/s**. But check the
regime first: weight-streaming time = 1.55 GB ÷ 834 GB/s ≈ **1.9 ms**, vs
measured fp16 TPOT ≈ 21 ms. Decode is running **11× above** the bandwidth
floor — gpt2-large at batch 1 on a 3090 is *overhead-bound*, not
bandwidth-bound. Prediction: halving bytes buys ~nothing, and bnb's LLM.int8
path *adds* per-matmul work (outlier split, int8 quant/dequant of
activations, two GEMMs, reassembly) → int8 should be **slower** than fp16.

**P3. Measured: int8 11.3 (0.24×), nf4 29.9 (0.64×).** Exactly the trap's
prediction. nf4 beats int8 because its fused dequant-into-GEMM kernel is much
cheaper than int8's mixed-precision decomposition, but it still loses to
fp16 — the model is too small and the regime too overhead-bound for byte
savings to pay. Quantization becomes a genuine *speed* win when (1) the model
is big enough that weight streaming dominates the step (tens of GB), (2) you
use kernels built for speed — Marlin, AWQ-GEMM, TRT-LLM W4A16 — that fuse
dequant into the GEMM at near-full bandwidth, and (3) you're in (or return
to) the bandwidth-bound regime — batch small enough not to be compute-bound,
overhead already removed (Module 3). Interview line: LLM.int8's extra work
per layer is the outlier decomposition (fp16 side-matmul + activation
quant/dequant); Marlin-class kernels exist precisely to make W4A16 *pay* on
the same 20-something-ms question.
