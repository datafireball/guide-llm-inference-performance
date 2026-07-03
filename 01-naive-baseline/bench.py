"""Module 1 — naive generation benchmark (the floor).

Re-forwards the ENTIRE growing sequence every step (use_cache=False), i.e.
O(n^2) attention recompute and a full-model re-forward per token. Every other
module is measured against this number.

    uv run python 01-naive-baseline/bench.py                # CPU
    uv run python 01-naive-baseline/bench.py --device cuda  # 3090
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import benchmark_generate, log_result  # noqa: E402
from bench.models import load_hf_model, naive_generate, as_step  # noqa: E402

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
        as_step(naive_generate, model, prompt_ids, args.tokens),
        label="naive", module="01-naive-baseline",
        warmup=1, iters=args.iters, device=device,
        dtype=str(next(model.parameters()).dtype).replace("torch.", ""),
        model=args.model,
        notes=f"full recompute each step, {args.tokens} new tokens",
    )
    print(res.pretty())
    print(f"\nlogged -> {log_result(res)}")


if __name__ == "__main__":
    main()
