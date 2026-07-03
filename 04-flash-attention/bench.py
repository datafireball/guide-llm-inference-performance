"""Module 4 — FlashAttention via SDPA backends.

Two views of the same technique:

  A. KERNEL microbench — the attention op alone, MATH vs EFFICIENT vs FLASH
     backends across sequence lengths. Shows the O(n) vs O(n^2) HBM-traffic
     story directly: watch MATH's memory blow up with n while FLASH's stays
     flat, and the time gap widen.

  B. MODEL-level — gpt2 end-to-end with attn_implementation eager vs sdpa,
     long-prompt prefill + decode, logged into the progression CSV.

    uv run python 04-flash-attention/bench.py --device cuda
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import benchmark_generate, log_result  # noqa: E402
from bench.models import kv_cache_generate, as_step  # noqa: E402


def kernel_microbench(device: str) -> None:
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import torch.nn.functional as F

    print("A. attention kernel alone — batch 8, 16 heads, head_dim 64, fp16")
    print(f"{'seq':>6} | {'MATH ms':>9} {'mem MB':>8} | {'EFFICIENT ms':>12} "
          f"{'mem MB':>8} | {'FLASH ms':>9} {'mem MB':>8}")
    backends = [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.FLASH_ATTENTION]
    for seq in (512, 1024, 2048, 4096, 8192):
        row = [f"{seq:>6}"]
        for be in backends:
            q, k, v = (torch.randn(8, 16, seq, 64, device=device,
                                   dtype=torch.float16) for _ in range(3))
            try:
                with sdpa_kernel(be):
                    F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - t0) / 10 * 1000
                    mem = torch.cuda.max_memory_allocated() / 2**20
                row.append(f"{ms:>9.3f} {mem:>8.0f}")
            except Exception:
                row.append(f"{'oom/n-a':>9} {'-':>8}")
            del q, k, v
            torch.cuda.empty_cache()
        print(" | ".join(row))
    print()


def model_level(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    # long prompt -> prefill actually matters (decode alone barely uses flash)
    prompt = ("Performance engineering for transformer inference. " * 60).strip()
    for impl in ("eager", "sdpa"):
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, attn_implementation=impl,
        ).to(args.device).eval()
        prompt_ids = tok(prompt, return_tensors="pt",
                         truncation=True, max_length=512).input_ids.to(args.device)
        res = benchmark_generate(
            as_step(kv_cache_generate, model, prompt_ids, args.tokens),
            label=f"attn-{impl}", module="04-flash-attention",
            warmup=1, iters=args.iters, device=args.device, dtype="float16",
            model=args.model, notes=f"512-token prompt prefill + decode, {impl}",
        )
        print(res.pretty()); print(f"logged -> {log_result(res)}\n")
        del model
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="cuda", choices=["cuda"])
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    kernel_microbench(args.device)
    model_level(args)


if __name__ == "__main__":
    main()
