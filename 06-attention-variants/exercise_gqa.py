"""Exercise 6 — implement grouped-query attention.

MHA -> GQA -> MQA is one function with one integer knob. Implement attention
where n_q_heads queries share n_kv_heads K/V heads (groups of
n_q_heads // n_kv_heads). Get the grouping right and you understand why the
KV cache shrinks by exactly that factor with (empirically) minor quality
loss.

Check yourself:   uv run pytest 06-attention-variants/test_exercise.py -q
"""
from __future__ import annotations

import torch


def gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q [B, Hq, Tq, D]; k, v [B, Hkv, Tk, D]; Hq % Hkv == 0.

    Return [B, Hq, Tq, D]: standard scaled-dot-product attention where query
    head i attends with K/V head (i // group), group = Hq // Hkv.

    Rules: build it from matmul/softmax yourself (no F.scaled_dot_product_
    attention) and do NOT materialize repeated K/V with repeat_interleave —
    use view/expand (zero-copy) or reshape q into groups. The zero-copy
    constraint IS the point: GQA saves bytes only if you don't copy the
    savings away.
    """
    B, Hq, Tq, D = q.shape
    Hkv = k.shape[1]
    group = Hq // Hkv
    # Instead of copying K/V up to Hq heads, fold the group of query heads
    # that SHARE a K/V head into the sequence dim: [B, Hq, Tq, D] ->
    # [B, Hkv, group*Tq, D]. Query heads i, i+1, ... i+group-1 are contiguous
    # in memory, so this is a pure view — zero bytes moved. Each K/V head is
    # then read ONCE by all its queries in a single batched matmul, which is
    # exactly the arithmetic-intensity win GQA exists to deliver.
    qg = q.reshape(B, Hkv, group * Tq, D)
    scores = (qg @ k.transpose(-1, -2)) / D ** 0.5   # [B, Hkv, group*Tq, Tk]
    attn = torch.softmax(scores, dim=-1)
    out = attn @ v                                   # [B, Hkv, group*Tq, D]
    # Un-fold back to per-query-head layout.
    return out.reshape(B, Hq, Tq, D)
