# Predict before you run — Module 1

Write your answers down **before** running `bench.py`. The point is not to be
right; it is to build the reflex of computing an expectation from first
principles, then explaining the gap. That reflex — number first, experiment
second — is the core skill of performance engineering.

Facts you need:

| Quantity | Value |
|---|---|
| GPT-2 parameters | 124 M |
| Weight bytes, fp32 (CPU run) | ~0.50 GB |
| Weight bytes, fp16 (3090 run) | ~0.25 GB |
| Your CPU's memory bandwidth (DDR4/DDR5, check your specs) | ~___ GB/s |
| RTX 3090 HBM bandwidth | 936 GB/s |
| FLOPs per generated token | ≈ 2 × params |

## P1. The bandwidth ceiling (if there were no waste)

A perfect decode step streams every weight byte from memory exactly once.

    ceiling (tok/s) = bandwidth / weight_bytes

- CPU ceiling for fp32 GPT-2: __________ tok/s
- 3090 ceiling for fp16 GPT-2: __________ tok/s

## P2. What the naive loop actually does

At step *k* the naive loop re-forwards **all** `n_prompt + k` tokens.

- Total token-forwards to generate 200 tokens from a 13-token prompt:
  sum over k of (13 + k) ≈ __________ (vs. 200 for an ideal loop)
- So the naive loop does roughly ______× more compute than necessary.

## P3. Your predictions

- Naive CPU throughput: __________ tok/s
- Naive 3090 throughput: __________ tok/s
- Will the 3090 be ~40× faster than CPU (its bandwidth ratio)? Why / why not?

## After running

Record measured vs. predicted, then explain the gap in 2-3 sentences.
Prediction misses are the interesting part — a 10× miss means your mental
model of where the time goes is wrong in a way worth fixing now, before the
techniques stack up. (Check your reasoning against `ANSWERS.md` on the
`solutions` branch.)
