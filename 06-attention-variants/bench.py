"""Module 6 — MHA vs GQA vs MQA: pay for exactly the KV bytes you read.

There's no pretrained gpt2 with switchable KV heads, so we isolate the
mechanism: a decode-shaped attention op (q_len=1 against a LONG cache) where
only n_kv_heads varies. Latency should track KV bytes read almost linearly —
that's the whole reason GQA/MQA exist. Also prints the KV-size table for real
model configs (the capacity story: cache bytes = concurrent users you can hold).

    uv run python 06-attention-variants/bench.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from bench.models import kv_bytes  # noqa: E402


def decode_attention_ms(n_q_heads: int, n_kv_heads: int, kv_len: int,
                        head_dim: int = 128, iters: int = 50) -> float:
    """One decode step: q [1, Hq, 1, d] vs cache [1, Hkv, kv_len, d] (GQA via
    expand — zero-copy, same bytes read from HBM as a real grouped kernel)."""
    import torch
    import torch.nn.functional as F

    q = torch.randn(1, n_q_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    k = torch.randn(1, n_kv_heads, kv_len, head_dim, device="cuda", dtype=torch.float16)
    v = torch.randn(1, n_kv_heads, kv_len, head_dim, device="cuda", dtype=torch.float16)
    group = n_q_heads // n_kv_heads
    kx = k.repeat_interleave(group, dim=1) if group > 1 else k
    vx = v.repeat_interleave(group, dim=1) if group > 1 else v
    # NOTE: repeat_interleave materializes -> upper bound on read cost; real
    # GQA kernels (FA2+) read each KV block once per group. enable_gqa=True in
    # newer SDPA does it properly:
    try:
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        kx, vx, gqa_native = k, v, True
    except (TypeError, RuntimeError):
        gqa_native = False

    def run():
        if gqa_native:
            return F.scaled_dot_product_attention(q, kx, vx, enable_gqa=True)
        return F.scaled_dot_product_attention(q, kx, vx)

    for _ in range(5):
        run()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main() -> None:
    import torch

    kv_len = 16384
    print(f"decode-shaped attention, 32 query heads, head_dim 128, cache {kv_len} tokens\n")
    print(f"{'variant':<10} {'kv_heads':>8} {'KV MB read':>11} {'ms/step':>9} {'speedup':>8}")
    rows = []
    base_ms = None
    for name, n_kv in (("MHA", 32), ("GQA-8", 8), ("GQA-4", 4), ("MQA", 1)):
        mb = kv_bytes(1, n_kv, 128, kv_len) / 2**20
        ms = decode_attention_ms(32, n_kv, kv_len)
        base_ms = base_ms or ms
        rows.append({"variant": name, "n_kv_heads": n_kv,
                     "kv_mb": round(mb, 1), "ms": round(ms, 4),
                     "speedup": round(base_ms / ms, 2)})
        print(f"{name:<10} {n_kv:>8} {mb:>11.1f} {ms:>9.4f} {base_ms/ms:>7.2f}x")

    print("\nKV cache at 8192 ctx, fp16, batch 1 — the capacity story:")
    print(f"{'model':<22} {'layers':>6} {'kv_heads':>8} {'GB':>7}")
    for model, layers, n_kv, hd in (
        ("Llama-2-7B (MHA)", 32, 32, 128),
        ("Llama-3-8B (GQA-8)", 32, 8, 128),
        ("Mistral-7B (GQA-8)", 32, 8, 128),
        ("DeepSeek-V2 (MLA)", 60, 1, 576),   # latent: ~576-dim shared vector
    ):
        gb = kv_bytes(layers, n_kv, hd, 8192) / 2**30
        print(f"{model:<22} {layers:>6} {n_kv:>8} {gb:>7.2f}")

    out = REPO / "results" / "attn_variants.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
