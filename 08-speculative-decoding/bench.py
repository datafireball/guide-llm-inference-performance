"""Module 8 — speculative decoding benchmark.

Draft model proposes k tokens cheaply; target model verifies them in ONE
forward pass. Greedy acceptance: keep the longest matching prefix + one bonus
token from the target. Output is IDENTICAL to running the target alone —
that's the magic — you buy latency with the draft's cheap FLOPs.

    uv run python 08-speculative-decoding/bench.py --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import benchmark_generate, log_result  # noqa: E402
from bench.models import load_hf_model, kv_cache_generate, speculative_generate, as_step  # noqa: E402

PROMPT = "The history of computing began with mechanical devices such as"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="gpt2-large")
    ap.add_argument("--draft", default="distilgpt2")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    target, tok, device = load_hf_model(args.target, device=args.device)
    draft, _, _ = load_hf_model(args.draft, device=args.device)
    prompt_ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)

    # baseline: target alone (what speculation must beat)
    res = benchmark_generate(
        as_step(kv_cache_generate, target, prompt_ids, args.tokens),
        label="target-alone", module="08-speculative-decoding",
        warmup=1, iters=args.iters, device=device, dtype="float16",
        model=args.target, notes="kv-cache decode, no speculation",
    )
    print(res.pretty()); log_result(res); print()

    accept_stats = []

    def spec_step():
        r = speculative_generate(draft, target, tok, prompt_ids,
                                 k=args.k, new_tokens=args.tokens)
        accept_stats.append(r["mean_accept_per_pass"])
        return r["n_prompt"], r["new_tokens"], r["ttft_s"]

    res = benchmark_generate(
        spec_step, label=f"speculative-k{args.k}", module="08-speculative-decoding",
        warmup=1, iters=args.iters, device=device, dtype="float16",
        model=f"{args.target}+{args.draft}",
        notes=f"greedy spec decode, k={args.k}, "
              f"mean accepted/pass={sum(accept_stats)/max(len(accept_stats),1):.2f}",
    )
    print(res.pretty())
    print(f"\nmean tokens accepted per verify pass: "
          f"{sum(accept_stats)/max(len(accept_stats),1):.2f} (of {args.k} proposed + 1 bonus)")
    print(f"logged -> {log_result(res)}")


if __name__ == "__main__":
    main()
