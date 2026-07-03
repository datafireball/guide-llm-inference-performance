"""Module 3 — torch.compile + CUDA graphs benchmark (the gpt-fast recipe).

Three rungs on the same model/prompt/tokens as Modules 1-2:
    kv-cache eager            (Module 2's number, re-logged here for the chart)
    static cache + compile    (kernel fusion, no graph capture)
    static cache + reduce-overhead (CUDA graphs: one replayed graph per token)

    uv run python 03-compile-cudagraphs/bench.py --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import benchmark_generate, log_result  # noqa: E402
from bench.models import (  # noqa: E402
    load_hf_model, kv_cache_generate, compiled_static_generate, as_step,
)

PROMPT = "The key ideas that make large language model inference fast are"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--skip-eager", action="store_true")
    args = ap.parse_args()

    model, tok, device = load_hf_model(args.model, device=args.device)
    prompt_ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")

    if not args.skip_eager:
        res = benchmark_generate(
            as_step(kv_cache_generate, model, prompt_ids, args.tokens),
            label="kv-cache-eager", module="03-compile-cudagraphs",
            warmup=1, iters=args.iters, device=device, dtype=dtype,
            model=args.model, notes="reference point from Module 2",
        )
        print(res.pretty()); log_result(res); print()

    def compiled_step(mode):
        def gen(model_, ids_, n_):
            return compiled_static_generate(model_, ids_, n_, mode=mode)
        return as_step(gen, model, prompt_ids, args.tokens)

    # default mode: fusion without CUDA-graph capture
    res = benchmark_generate(
        compiled_step("default"),
        label="compile-default", module="03-compile-cudagraphs",
        warmup=2, iters=args.iters, device=device, dtype=dtype,
        model=args.model, notes="StaticCache + torch.compile(fullgraph)",
    )
    print(res.pretty()); log_result(res); print()

    # reduce-overhead: capture the decode step as a CUDA graph, replay per token
    res = benchmark_generate(
        compiled_step("reduce-overhead"),
        label="compile-cudagraphs", module="03-compile-cudagraphs",
        warmup=2, iters=args.iters, device=device, dtype=dtype,
        model=args.model, notes="StaticCache + reduce-overhead (CUDA graphs)",
    )
    print(res.pretty()); print(f"\nlogged -> {log_result(res)}")


if __name__ == "__main__":
    main()
