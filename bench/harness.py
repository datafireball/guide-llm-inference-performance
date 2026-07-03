"""Reusable timing / memory / tokens-per-second harness.

Design goals
------------
* **One source of truth for metrics.** Every module reports the same numbers so a
  KV-cache run in Module 2 is directly comparable to a vLLM run in Module 7.
* **Framework-agnostic.** You hand `benchmark_generate` a *step function* that
  produces some tokens and returns how many new tokens it produced. Whether that's
  a from-scratch PyTorch loop, a HF `model.generate`, or an HTTP call to a vLLM
  server is irrelevant to the harness.
* **Honest measurement.** We separate *prefill* (time to first token, TTFT) from
  *decode* (per-token latency), warm up before timing, and synchronize CUDA so the
  numbers aren't lies told by asynchronous kernel launches.

Metrics captured (see the curriculum's Module 0 for definitions)
    throughput_tok_s : decode tokens / decode seconds   (the headline "tok/s")
    ttft_ms          : time to first token (prefill-dominated)
    tpot_ms          : time per output token = mean inter-token latency
    itl_p50/p90/p99  : inter-token latency percentiles — the tail matters because
                       serving SLOs are written against p99, not the mean; only
                       populated when the step fn reports per-token times
    total_tok_s      : total new tokens / total wall time (matters for batching)
    peak_mem_mb      : peak allocated GPU memory during the run (CUDA only)

Usage
-----
    from bench import benchmark_generate, log_result

    def step():
        # produce tokens; return (num_prompt_tokens, num_new_tokens, first_token_seconds)
        ...

    res = benchmark_generate(step, label="kv-cache", module="02-kv-cache",
                             warmup=1, iters=3)
    print(res.pretty())
    log_result(res)          # appends a row to results/progression.csv
"""

from __future__ import annotations

import csv
import platform
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

# results/progression.csv sits at the repo root, two levels up from this file.
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = REPO_ROOT / "results" / "progression.csv"

# torch is optional at import time so `bench/plot.py` (matplotlib-only) and CPU-only
# users don't pay for it, and so `import bench` never hard-fails on a machine
# without torch installed yet.
try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover - torch genuinely optional here
    torch = None  # type: ignore
    _HAS_TORCH = False


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class BenchResult:
    """One benchmarked configuration. Rows in progression.csv are these, flattened."""

    module: str                 # e.g. "02-kv-cache"
    label: str                  # e.g. "kv-cache-optimized"
    throughput_tok_s: float     # decode tokens / sec  <- the headline number
    ttft_ms: float              # time to first token
    tpot_ms: float              # mean time per output token
    total_tok_s: float          # all new tokens / total wall time
    new_tokens: int             # new tokens generated per iteration
    itl_p50_ms: float = 0.0     # inter-token latency percentiles; 0 = not measured
    itl_p90_ms: float = 0.0
    itl_p99_ms: float = 0.0
    batch_size: int = 1
    peak_mem_mb: float = 0.0
    device: str = "cpu"
    dtype: str = "float32"
    model: str = ""
    notes: str = ""
    iters: int = 1
    # populated from device_info() at log time if left empty
    hardware: str = ""

    def pretty(self) -> str:
        return (
            f"[{self.module} · {self.label}]\n"
            f"  throughput : {self.throughput_tok_s:8.1f} tok/s   (decode)\n"
            f"  total      : {self.total_tok_s:8.1f} tok/s   (incl. prefill, x{self.batch_size} batch)\n"
            f"  TTFT       : {self.ttft_ms:8.1f} ms\n"
            f"  TPOT       : {self.tpot_ms:8.2f} ms/tok\n"
            + (f"  ITL p50/p90/p99 : {self.itl_p50_ms:.2f} / {self.itl_p90_ms:.2f}"
               f" / {self.itl_p99_ms:.2f} ms\n" if self.itl_p99_ms else "")
            +
            f"  peak mem   : {self.peak_mem_mb:8.1f} MB\n"
            f"  device     : {self.device} · {self.dtype} · {self.model or 'n/a'}"
        )


# --------------------------------------------------------------------------- #
# Environment introspection
# --------------------------------------------------------------------------- #
def device_info() -> dict:
    """Best-effort description of the machine, so CSV rows are self-documenting."""
    info = {
        "hardware": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "cuda": False,
        "gpu": "",
    }
    if _HAS_TORCH and torch.cuda.is_available():
        info["cuda"] = True
        info["gpu"] = torch.cuda.get_device_name(0)
        info["hardware"] = info["gpu"]
    return info


def _sync() -> None:
    if _HAS_TORCH and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak_mem() -> None:
    if _HAS_TORCH and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_mem_mb() -> float:
    if _HAS_TORCH and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


# --------------------------------------------------------------------------- #
# Core benchmark
# --------------------------------------------------------------------------- #
StepFn = Callable[[], "tuple"]
"""A step function runs one full generation and returns either
       (num_prompt_tokens, num_new_tokens, first_token_seconds)
or, to unlock tail-latency percentiles,
       (num_prompt_tokens, num_new_tokens, first_token_seconds, token_times_s)
where `token_times_s` is a list of per-decode-token latencies in seconds (one
entry per token after the first). `first_token_seconds` is wall time from call
start until the first new token was produced (i.e. the prefill / TTFT). If your
backend can't isolate that, return the total time and set ttft accordingly —
just be consistent across compared runs.
"""


def _percentile(sorted_vals: "list[float]", q: float) -> float:
    """Linear-interpolated percentile of an already-sorted list (q in [0, 100])."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def benchmark_generate(
    step: StepFn,
    *,
    label: str,
    module: str,
    batch_size: int = 1,
    warmup: int = 1,
    iters: int = 3,
    device: str = "cpu",
    dtype: str = "float32",
    model: str = "",
    notes: str = "",
) -> BenchResult:
    """Time a generation `step`, separating prefill (TTFT) from decode throughput.

    We run `warmup` untimed iterations first (critical on CUDA and mandatory when
    `torch.compile` is involved — the first call pays compilation cost), then time
    `iters` iterations and report the median-ish aggregate.
    """
    for _ in range(max(0, warmup)):
        step()
        _sync()

    _reset_peak_mem()
    per_iter_total_s: list[float] = []
    per_iter_ttft_s: list[float] = []
    per_iter_decode_s: list[float] = []
    all_token_times_s: list[float] = []   # pooled across iters -> percentiles
    n_new = 0
    n_prompt = 0

    for _ in range(iters):
        _sync()
        t0 = time.perf_counter()
        ret = step()
        _sync()
        total_s = time.perf_counter() - t0

        n_prompt, n_new, ttft_s = ret[0], ret[1], ret[2]
        if len(ret) > 3 and ret[3]:
            all_token_times_s.extend(ret[3])

        per_iter_total_s.append(total_s)
        per_iter_ttft_s.append(ttft_s)
        # decode time = everything after the first token; guard tiny/edge cases
        decode_s = max(total_s - ttft_s, 1e-9)
        per_iter_decode_s.append(decode_s)

    total_s = statistics.median(per_iter_total_s)
    ttft_s = statistics.median(per_iter_ttft_s)
    decode_s = statistics.median(per_iter_decode_s)

    # decode throughput excludes the very first token (that one is the TTFT)
    decode_tokens = max(n_new - 1, 1) * batch_size
    throughput = decode_tokens / decode_s
    total_tokens = n_new * batch_size
    total_throughput = total_tokens / total_s
    tpot_ms = (decode_s / max(n_new - 1, 1)) * 1000.0

    itl = sorted(all_token_times_s)
    itl_p50 = _percentile(itl, 50) * 1000.0
    itl_p90 = _percentile(itl, 90) * 1000.0
    itl_p99 = _percentile(itl, 99) * 1000.0

    return BenchResult(
        module=module,
        label=label,
        throughput_tok_s=round(throughput, 2),
        ttft_ms=round(ttft_s * 1000.0, 2),
        tpot_ms=round(tpot_ms, 3),
        itl_p50_ms=round(itl_p50, 3),
        itl_p90_ms=round(itl_p90, 3),
        itl_p99_ms=round(itl_p99, 3),
        total_tok_s=round(total_throughput, 2),
        new_tokens=n_new,
        batch_size=batch_size,
        peak_mem_mb=round(_peak_mem_mb(), 1),
        device=device,
        dtype=dtype,
        model=model,
        notes=notes,
        iters=iters,
    )


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
_FIELDS = [
    "module", "label", "throughput_tok_s", "total_tok_s", "ttft_ms", "tpot_ms",
    "itl_p50_ms", "itl_p90_ms", "itl_p99_ms",
    "new_tokens", "batch_size", "peak_mem_mb", "device", "dtype", "model",
    "iters", "hardware", "notes",
]


def log_result(res: BenchResult, csv_path: Optional[Path] = None) -> Path:
    """Append one result row to results/progression.csv (creating it with a header)."""
    path = Path(csv_path) if csv_path else RESULTS_CSV
    path.parent.mkdir(parents=True, exist_ok=True)

    if not res.hardware:
        res.hardware = device_info()["hardware"]

    row = {k: asdict(res).get(k, "") for k in _FIELDS}
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return path


# --------------------------------------------------------------------------- #
# Self-test: a fake backend so the harness is runnable with zero deps / no model.
#   python -m bench.harness
# It sleeps to simulate prefill + decode, proving the plumbing end-to-end.
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    def fake_step() -> "tuple[int, int, float, list[float]]":
        prompt_tokens, new_tokens = 16, 32
        prefill_s = 0.02
        per_token_s = 0.004
        time.sleep(prefill_s)          # simulate prefill
        first = prefill_s
        token_times = []
        for i in range(new_tokens - 1):
            # every 8th token is a simulated straggler so p99 > p50 in the output
            dt = per_token_s * (3.0 if i % 8 == 7 else 1.0)
            time.sleep(dt)             # simulate decode step
            token_times.append(dt)
        return prompt_tokens, new_tokens, first, token_times

    print("Running harness self-test with a fake backend (no model needed)...\n")
    res = benchmark_generate(
        fake_step, label="selftest", module="bench",
        warmup=1, iters=3, device="cpu", model="fake",
        notes="harness plumbing self-test",
    )
    print(res.pretty())
    path = log_result(res)
    print(f"\nLogged to {path}")
