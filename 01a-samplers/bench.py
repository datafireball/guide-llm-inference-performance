"""Module 1a — what does sampling COST per token?

Module 3 gets decode to ~1.4 ms/token on the 3090. Here you measure how many
microseconds each sampler adds on a real [50257] logits vector — and discover
that a naive top-p (full vocab sort, every token) is not free at that pace.

    uv run python 01a-samplers/bench.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def timeit_us(fn, device, iters=200) -> float:
    for _ in range(10):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> None:
    try:
        from exercise_samplers import greedy, temperature, top_k, top_p, min_p
        greedy(torch.zeros(4))
    except NotImplementedError:
        print("exercise_samplers.py not implemented yet — benchmarking the "
              "solutions branch reference instead requires: git switch solutions")
        return

    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        logits = torch.randn(50257, device=device)
        g = (torch.Generator(device=device).manual_seed(0))
        rows = [
            ("greedy (argmax)", lambda: greedy(logits)),
            ("temperature", lambda: temperature(logits, 0.8)),
            ("top-k 50", lambda: top_k(logits, 50)),
            ("top-p 0.9 (sorts!)", lambda: top_p(logits, 0.9)),
            ("min-p 0.05 (no sort)", lambda: min_p(logits, 0.05)),
            ("multinomial draw", lambda: torch.multinomial(
                torch.softmax(logits, -1), 1, generator=g)),
        ]
        print(f"\n[{device}] sampler cost on [50257] logits "
              f"(decode budget @728 tok/s = 1374 µs/token)")
        for name, fn in rows:
            us = timeit_us(fn, device)
            share = us / 1374 * 100
            print(f"  {name:<22} {us:>8.1f} µs   ({share:>4.1f}% of a "
                  f"CUDA-graphs token)")


if __name__ == "__main__":
    main()
