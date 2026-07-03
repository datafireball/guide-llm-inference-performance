"""Module 2 — KV cache benchmark.

Identical model, prompt, and token budget as Module 1; the ONLY change is
use_cache=True + past_key_values (prefill once, then one-token forwards).
The diff between the two bench.py files IS the technique.

    uv run python 02-kv-cache/bench.py                # CPU, compare to Module 1
    uv run python 02-kv-cache/bench.py --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import benchmark_generate, log_result  # noqa: E402
from bench.models import load_hf_model, kv_cache_generate, as_step  # noqa: E402

PROMPT = "The key ideas that make large language model inference fast are"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    model, tok, device = load_hf_model(args.model, device=args.device)
    prompt_ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)

    res = benchmark_generate(
        as_step(kv_cache_generate, model, prompt_ids, args.tokens),
        label="kv-cache", module="02-kv-cache",
        warmup=1, iters=args.iters, device=device,
        dtype=str(next(model.parameters()).dtype).replace("torch.", ""),
        model=args.model,
        notes=f"prefill once + 1-token forwards, {args.tokens} new tokens",
    )
    print(res.pretty())
    print(f"\nlogged -> {log_result(res)}")


if __name__ == "__main__":
    main()
