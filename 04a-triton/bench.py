"""Module 4a — your kernels vs the frameworks, on your silicon.

    uv run python 04a-triton/bench.py            # uses kernels.py (reference)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kernels import add, fa_forward, softmax  # noqa: E402


def ms(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main() -> None:
    assert torch.cuda.is_available()

    x = torch.randn(4096 * 4096, device="cuda")
    y = torch.randn_like(x)
    print(f"add 16M      triton {ms(lambda: add(x, y)):7.3f} ms   "
          f"torch {ms(lambda: x + y):7.3f} ms   (bandwidth-bound: tie expected)")

    for rows, cols in ((4096, 4096), (128, 50257)):
        a = torch.randn(rows, cols, device="cuda")
        t_tri = ms(lambda: softmax(a))
        t_tch = ms(lambda: torch.softmax(a, -1))
        print(f"softmax {rows}x{cols:<6} triton {t_tri:7.3f} ms   "
              f"torch {t_tch:7.3f} ms   ({t_tch / t_tri:.2f}x)")

    H, D = 16, 64
    print(f"\nattention forward, {H} heads x head_dim {D}, fp16, causal")
    print(f"{'seq':>6} {'yours ms':>9} {'SDPA(flash) ms':>15} {'naive-math ms':>14}")
    for N in (1024, 4096, 8192):
        q, k, v = (torch.randn(H, N, D, device="cuda", dtype=torch.float16)
                   for _ in range(3))
        t_mine = ms(lambda: fa_forward(q, k, v, causal=True), iters=10)
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            t_sdpa = ms(lambda: torch.nn.functional.scaled_dot_product_attention(
                q[None], k[None], v[None], is_causal=True), iters=10)
        try:
            with sdpa_kernel(SDPBackend.MATH):
                t_math = ms(lambda: torch.nn.functional.scaled_dot_product_attention(
                    q[None], k[None], v[None], is_causal=True), iters=3)
            math_s = f"{t_math:14.3f}"
        except torch.cuda.OutOfMemoryError:
            math_s = f"{'OOM':>14}"
        print(f"{N:>6} {t_mine:>9.3f} {t_sdpa:>15.3f} {math_s}")
    print("\nDao's hand-tuned CUDA beats your afternoon Triton kernel — but "
          "yours is the same ALGORITHM, and it destroys the naive one. "
          "That's the lesson.")


if __name__ == "__main__":
    main()
