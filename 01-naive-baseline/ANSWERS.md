# Module 1 — Answer Key

Measured (this machine, `results/progression.csv`): naive CPU **9.23 tok/s**
(TPOT 108 ms), naive 3090 **133 tok/s** (TPOT 7.5 ms). Constants: CPU
24.5 GB/s; 3090 834 GB/s, 67.4 fp16 TFLOP/s, 11.56 µs/launch.

## Explain-it-back

**1. What work is repeated between step k and step k+1?**
Everything for the first n_prompt+k tokens: their embeddings, every layer's
Q/K/V projections, attention outputs, MLPs, layernorms. Step k+1 recomputes
all of it bit-identically and throws it away, keeping only the final
position's logits. The only genuinely new work is one token's forward pass.

**2. Why O(n²), and which part is the n²?**
Step k forwards n_prompt+k tokens, so total token-forwards for n new tokens is
Σ(n_prompt+k) ≈ n²/2 — that quadratic sum of *whole-model* forwards is the
dominant n². (Pedantically there's an n³ hiding inside: the attention within
step k is itself O(k²), so total attention FLOPs are O(n³) — but for short
sequences the re-forwarded MLPs/projections dominate.)

**3. Same code on the 3090 — what speeds up, what doesn't?**
The redundant re-forward becomes almost free: a 113-token forward and a
1-token forward launch the *same number of kernels*, and the GPU eats the
extra columns in parallel. What does NOT speed up: the per-step overhead —
Python driving the loop and ~hundreds of kernel launches at 11.56 µs each.
Measured proof: naive on the 3090 hits 133 tok/s while the KV-cached loop
manages only 139 — nearly identical, because both are overhead-bound, not
compute-bound. On CPU the same recompute cost 9.2 vs 34.9 tok/s (3.8×),
because CPU compute is scarce and the waste actually hurt.

**4. Smallest change that removes the recompute?**
Pass `use_cache=True`, keep the returned `past_key_values`, and feed the model
only the newest token each step. That is the whole of Module 2.

## PREDICT.md — worked arithmetic

**P1. Bandwidth ceilings.**
GPT-2 fp32 weights = 124M × 4 B ≈ 0.50 GB; fp16 ≈ 0.25 GB.
- CPU: 24.5 GB/s ÷ 0.50 GB ≈ **49 tok/s** ceiling.
- 3090: 834 GB/s ÷ 0.25 GB ≈ **3,340 tok/s** ceiling.

**P2. What the naive loop actually does.**
200 tokens from a 13-token prompt: Σ_{k=0}^{199}(13+k) = 200·13 + 199·200/2 =
2,600 + 19,900 = **22,500 token-forwards**, vs 200 ideal → **~113×** more
compute than necessary. (Average ~112.5 tokens forwarded per step.)

**P3. Predictions vs measured.**
- CPU: the naive loop is *compute*-bound, not bandwidth-bound. Per step:
  2 × 124M × 112.5 ≈ 28 GFLOP; at the measured 0.73 fp32 TFLOP/s that's
  ~38 ms/token → ~26 tok/s at perfect matmul efficiency. Measured: **9.23
  tok/s** (TPOT 108 ms) — the CPU achieves ~35% of its peak here (attention,
  small-matmul inefficiency, Python). Reasonable prediction: 10–25 tok/s.
- 3090: **133 tok/s** measured. The re-forward is parallelized away, so the
  floor is per-step overhead: ~7.5 ms/step ÷ 11.56 µs ≈ ~650 launch-slots'
  worth of overhead per token — this is an overhead-bound number, miles from
  both the 3,340 tok/s bandwidth ceiling and any compute limit.
- Will the 3090 be ~34× faster (bandwidth ratio 834/24.5)? **No — measured
  14.4×** (133/9.23). Bandwidth ratios only transfer when both sides are
  bandwidth-bound; here the CPU is compute-bound and the GPU is
  overhead-bound, so the ratio you get is "CPU matmul speed vs GPU launch
  overhead," which no spec sheet prints. This mismatch is the module's real
  lesson: identify the *regime* before you extrapolate.
