# Predict before you run — Module 5

gpt2-large: 774M params. fp16 weights ≈ 1.55 GB.

## P1. Memory

- int8 weights ≈ __________ GB, nf4 ≈ __________ GB
- Will peak_mem_mb fall by exactly these ratios? What else lives in memory
  (activations, KV cache, CUDA context) that doesn't shrink?

## P2. Speed — the trap question

Module 0 measured your 3090 at 834 GB/s. If decode were purely
weight-bandwidth-bound, halving the bytes should ~double tok/s.

- fp16 measured (Module 8 logged it): ~48 tok/s for gpt2-large
- Pure-bandwidth prediction for int8: __________ tok/s
- Now the trap: is gpt2-large at batch 1 on a 3090 actually
  bandwidth-bound? Check: weight-streaming time per token at 834 GB/s =
  __________ ms vs measured TPOT ≈ 21 ms. What regime are you really in,
  and what does that predict for bnb int8 (which adds dequant work per
  matmul)?

## P3. Your predictions

- quant-int8 tok/s: __________ (higher or lower than fp16?)
- quant-nf4 tok/s: __________
- Under what three conditions does quantization become a genuine *speed* win,
  not just a capacity win? (model size, kernel choice, batch/regime)

## After running

Explain the int8 number you actually got. If it's ~4× SLOWER than fp16:
which specific extra work did LLM.int8's mixed-precision path add per layer,
and which quant kernels (Marlin, AWQ-GEMM, TRT-LLM W4A16) are built to avoid
it? This gap — "quantization ≠ automatically faster" — is a favorite
interview probe.
