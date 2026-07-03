"""Module 0 — measure YOUR machine's roofline constants.

Every prediction in the PREDICT.md worksheets divides by two numbers: memory
bandwidth and peak matmul throughput. Spec sheets lie (or quote unreachable
peaks); measure what your silicon actually delivers and use THOSE numbers.

Writes results/machine.json — later modules' predictions cite it.

    uv run python 00-foundations/bench.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def measure_bandwidth_gb_s(device: str, mb: int = 1024) -> float:
    """Achieved read+write bandwidth via a large tensor copy (2x traffic)."""
    import torch

    n = mb * 2**20 // 4
    src = torch.randn(n, device=device)
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        dst.copy_(src)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    bytes_moved = 2 * src.numel() * 4  # read src + write dst
    return bytes_moved / dt / 1e9


def measure_matmul_tflops(device: str, n: int = 4096, dtype_name: str = "fp16") -> float:
    import torch

    dtype = {"fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    if device == "cpu" and dtype is torch.float16:
        return 0.0
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    for _ in range(3):
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        a @ b
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return 2 * n**3 / dt / 1e12


def main() -> None:
    import torch

    out: dict = {"cpu": {}, "cuda": {}}
    out["cpu"]["bandwidth_gb_s"] = round(measure_bandwidth_gb_s("cpu"), 1)
    out["cpu"]["matmul_tflops_fp32"] = round(measure_matmul_tflops("cpu", 2048, "fp32"), 2)

    if torch.cuda.is_available():
        out["cuda"]["name"] = torch.cuda.get_device_name(0)
        out["cuda"]["bandwidth_gb_s"] = round(measure_bandwidth_gb_s("cuda"), 1)
        out["cuda"]["matmul_tflops_fp16"] = round(measure_matmul_tflops("cuda", 8192, "fp16"), 1)
        out["cuda"]["matmul_tflops_fp32"] = round(measure_matmul_tflops("cuda", 8192, "fp32"), 1)
        out["cuda"]["kernel_launch_us"] = _measure_launch_overhead_us()

    path = REPO / "results" / "machine.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwritten -> {path}")

    if torch.cuda.is_available():
        bw = out["cuda"]["bandwidth_gb_s"]
        print(f"\nYour 936 GB/s-rated GPU actually delivers ~{bw:.0f} GB/s.")
        print(f"Batch-1 fp16 decode ceilings with THAT number:")
        for name, gb in (("gpt2 124M", 0.25), ("Llama-3.2-1B", 2.5),
                         ("Llama-3-8B", 16.0)):
            print(f"  {name:<14} {bw / gb:>8.0f} tok/s")


def _measure_launch_overhead_us() -> float:
    """Time a kernel too small to measure: what's left is launch overhead."""
    import torch

    x = torch.ones(16, device="cuda")
    for _ in range(50):
        x.add_(1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 2000
    for _ in range(iters):
        x.add_(1)
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / iters * 1e6, 2)


if __name__ == "__main__":
    main()
