"""Module 3a — record Chrome traces of three decode variants.

Writes results/traces/{naive,kv_cache_eager,compiled_cudagraphs}.json and
prints each variant's top ops by self CUDA time. Load the traces at
https://ui.perfetto.dev and do the README's "find it in the trace" list.

    uv run python 03a-profiling/profile_decode.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from bench.models import (  # noqa: E402
    load_hf_model, naive_generate, kv_cache_generate, compiled_static_generate,
)

TRACE_DIR = REPO / "results" / "traces"
PROMPT = "The key ideas that make large language model inference fast are"
N_TOKENS = 8            # keep traces small enough for the browser


def profile_variant(name: str, fn) -> None:
    import torch
    from torch.profiler import ProfilerActivity, profile

    fn()                                    # warmup outside the profiler
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    out = TRACE_DIR / f"{name}.json"
    prof.export_chrome_trace(str(out))
    print(f"\n=== {name}  (trace -> {out.relative_to(REPO)}) ===")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=8))


def main() -> None:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    model, tok, device = load_hf_model("gpt2", device="cuda")
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)

    profile_variant("naive", lambda: naive_generate(model, ids, N_TOKENS))
    profile_variant("kv_cache_eager", lambda: kv_cache_generate(model, ids, N_TOKENS))
    # compile fully (incl. cudagraph capture) BEFORE profiling so the trace
    # shows steady-state replays, not compilation
    compiled_static_generate(model, ids, N_TOKENS, mode="reduce-overhead")
    profile_variant(
        "compiled_cudagraphs",
        lambda: compiled_static_generate(model, ids, N_TOKENS, mode="reduce-overhead"))

    print("\nOpen https://ui.perfetto.dev and load each results/traces/*.json.")
    print("Work through 'Find it in the trace' in 03a-profiling/README.md.")


if __name__ == "__main__":
    main()
