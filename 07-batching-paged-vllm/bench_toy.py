"""Module 7A — scheduling policy is worth more than any kernel.

Same model, same paged-KV engine, same kernels; ONLY the admission policy
changes. 32 mixed-length requests (the realistic case — uniform lengths
flatter static batching):

    sequential : one request at a time            (Module 1-3's world)
    static     : batches of 8, admit only when the whole batch drained
    continuous : refill every step (Orca/vLLM)

    uv run python 07-batching-paged-vllm/bench_toy.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.harness import BenchResult, log_result  # noqa: E402


def make_requests(tok, n=32, seed=1234):
    """Mixed lengths from a fixed seed — reproducible without randomness."""
    from toy_engine import Request

    base = ("The performance of large language model serving depends on "
            "memory management, batching policy, and kernel efficiency. " * 4)
    reqs = []
    for i in range(n):
        p_len = 8 + (i * 7919) % 57          # 8..64 prompt tokens
        n_new = 16 + (i * 104729) % 113      # 16..128 new tokens
        ids = tok(base, return_tensors="pt").input_ids[0][:p_len]
        reqs.append(Request(i, ids, max_new_tokens=n_new))
    return reqs


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    from toy_engine import ContinuousBatcher, MinimalGPT2

    assert torch.cuda.is_available(), "Module 7 needs the GPU"
    model = MinimalGPT2.from_hf("gpt2", device="cuda", dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained("gpt2")

    policies = [
        ("toy-sequential", dict(max_batch=1)),
        ("toy-static-8", dict(max_batch=8, admit_only_when_idle=True)),
        ("toy-continuous-8", dict(max_batch=8)),
        ("toy-continuous-16", dict(max_batch=16)),
    ]
    print(f"{'policy':<18} {'total tok/s':>11} {'wall s':>8} "
          f"{'TTFT p50 ms':>12} {'TTFT p99 ms':>12}")
    for label, kw in policies:
        engine = ContinuousBatcher(model, n_kv_blocks=1024, **kw)
        stats = engine.run(make_requests(tok))
        print(f"{label:<18} {stats['total_tok_s']:>11} {stats['wall_s']:>8} "
              f"{stats['ttft_p50_ms']:>12} {stats['ttft_p99_ms']:>12}")
        res = BenchResult(
            module="07-batching-paged-vllm", label=label,
            throughput_tok_s=stats["total_tok_s"],
            ttft_ms=stats["ttft_p50_ms"], tpot_ms=0.0,
            total_tok_s=stats["total_tok_s"],
            new_tokens=stats["total_new_tokens"],
            batch_size=kw.get("max_batch", 1),
            device="cuda", dtype="float16", model="gpt2 (toy engine)",
            notes=f"32 mixed-len requests; TTFT p99 {stats['ttft_p99_ms']} ms",
        )
        log_result(res)
    print("\nlogged -> results/progression.csv")
    print("Run 07-batching-paged-vllm/bench_vllm.py next: same idea, "
          "fused kernels, a real model.")


if __name__ == "__main__":
    main()
