"""Exercise 3 — build the static KV cache that CUDA graphs demand.

CUDA graphs replay a frozen kernel sequence on frozen memory addresses. A
cache grown with `torch.cat` allocates a NEW tensor every step — new address,
graph invalid. The fix used by every serious engine (gpt-fast, vLLM, TRT-LLM):
pre-allocate `max_len` up front and write each step's K/V in place.

Implement `StaticKVCache`. The tests verify the two properties that matter:
  1. correctness — reads back exactly what a torch.cat cache would hold
  2. address stability — the buffer's data_ptr NEVER changes across updates
     (that's the property CUDA graphs need; torch.cat fails it)

Check yourself:   uv run pytest 03-compile-cudagraphs/test_exercise.py -q
"""
from __future__ import annotations

import torch


class StaticKVCache:
    """Pre-allocated K/V storage for one attention layer.

    Layout: [batch, n_heads, max_len, head_dim] for each of K and V.
    """

    def __init__(self, batch: int, n_heads: int, max_len: int, head_dim: int,
                 dtype=torch.float32, device="cpu"):
        # Allocate ONCE at full max_len. This address never changes again —
        # exactly the invariant CUDA graphs need to replay a frozen kernel
        # sequence against frozen pointers.
        self.k = torch.zeros(batch, n_heads, max_len, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros(batch, n_heads, max_len, head_dim, dtype=dtype, device=device)

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor, pos: int) -> None:
        """Write k_new/v_new (shape [batch, n_heads, t, head_dim]) at position
        `pos` — in place. No allocation, no cat."""
        # Sliced assignment copies INTO the existing buffer (an in-place op on
        # a view) — no new tensor, no new address. torch.cat would allocate a
        # fresh tensor every step and invalidate any captured graph.
        t = k_new.shape[2]
        self.k[:, :, pos:pos + t] = k_new
        self.v[:, :, pos:pos + t] = v_new

    def view(self, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (k, v) covering positions [0, length) — as views, not copies."""
        # Basic slicing returns views sharing the buffer's storage: attention
        # reads the live prefix without ever copying the cache.
        return self.k[:, :, :length], self.v[:, :, :length]
