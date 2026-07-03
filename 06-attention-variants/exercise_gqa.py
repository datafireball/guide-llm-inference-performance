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
    raise NotImplementedError("~8 lines")
