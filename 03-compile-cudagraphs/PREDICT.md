# Predict before you run — Module 3

## P1. Name the regime

After Module 2, each decode step forwards one token through a 124M model on a
GPU that can do 71 TFLOP/s (fp16) and stream 936 GB/s.

- FLOPs per decode step ≈ 2 × 124M = ______ MFLOP → at 71 TFLOP/s: ______ µs
- Weight bytes per step (fp16) = 0.25 GB → at 936 GB/s: ______ µs
- A CUDA kernel launch costs ~5-10 µs and a GPT-2 step launches **hundreds**
  of kernels. Total launch overhead per step: roughly ______ µs

Which of the three numbers is biggest? That's your bottleneck, and it's
neither compute nor bandwidth. (Horace He calls this *overhead-bound*.)

## P2. Your predictions

- KV-cache eager on the 3090 (from Module 2): ______ tok/s
- + torch.compile (fused kernels, Python out of the loop): ______ tok/s
- + CUDA graphs (`reduce-overhead`: ONE launch per token): ______ tok/s
- Raschka saw ~4× on an A100 for a 0.6B model. Should a 124M model on a 3090
  see more or less than 4×? Why?

## P3. The static-shape contract

CUDA graphs replay a frozen kernel sequence on frozen memory addresses.

- Why does that force the KV cache to be **pre-allocated** (StaticCache) rather
  than grown with `torch.cat`?
- What would happen if each benchmark run created a fresh cache tensor?
  (bench/models.py::compiled_static_generate answers this in a comment — but
  reason it out first.)

## After running

Measured vs. predicted, plus: read the ITL p50 vs p99 columns. Compile should
tighten the *distribution*, not just the mean — why?
