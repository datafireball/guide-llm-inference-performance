"""Module 7B — the real thing: vLLM on the same workload as the toy engine.

Same 32 mixed-length greedy requests as bench_toy.py, same gpt2 — so the gap
between toy-continuous (~219 total tok/s) and vLLM is exactly the value of
fused paged-attention kernels, CUDA graphs, and a production scheduler. Then
the same workload on a modern 1.5B model to show it's not a toy-model trick.

NOTE: runs under the isolated vLLM env:
    .venv-vllm/bin/python 07-batching-paged-vllm/bench_vllm.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from bench.harness import BenchResult, log_result  # noqa: E402


def workload(n=32):
    """Same pseudo-random mix as bench_toy.make_requests."""
    base = ("The performance of large language model serving depends on "
            "memory management, batching policy, and kernel efficiency. " * 4)
    words = base.split()
    reqs = []
    for i in range(n):
        p_len = 8 + (i * 7919) % 57
        n_new = 16 + (i * 104729) % 113
        reqs.append((" ".join(words[: max(p_len // 2, 4)]), n_new))
    return reqs


def bench_model(model: str, label: str) -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, gpu_memory_utilization=0.80, enforce_eager=False,
              max_model_len=1024)
    reqs = workload()
    prompts = [p for p, _ in reqs]
    params = [SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
              for _, n in reqs]

    llm.generate(prompts[:2], params[:2])          # warmup
    t0 = time.perf_counter()
    outs = llm.generate(prompts, params)
    wall = time.perf_counter() - t0
    total_new = sum(len(o.outputs[0].token_ids) for o in outs)

    res = BenchResult(
        module="07-batching-paged-vllm", label=label,
        throughput_tok_s=round(total_new / wall, 1),
        ttft_ms=0.0, tpot_ms=0.0,
        total_tok_s=round(total_new / wall, 1),
        new_tokens=total_new, batch_size=32,
        device="cuda", dtype="auto", model=model,
        notes="same 32-request mixed workload as bench_toy.py",
    )
    print(f"\n{label}: {total_new} tokens in {wall:.2f}s "
          f"= {total_new / wall:.0f} total tok/s")
    log_result(res)

    del llm
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()


def main() -> None:
    bench_model("gpt2", "vllm-gpt2")
    bench_model("Qwen/Qwen2.5-1.5B-Instruct", "vllm-qwen2.5-1.5b")
    print("\nlogged -> results/progression.csv")


if __name__ == "__main__":
    main()
