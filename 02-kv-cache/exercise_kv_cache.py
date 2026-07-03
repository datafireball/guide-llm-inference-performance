"""Exercise 2 — implement KV-cached greedy decoding yourself.

The correctness property that makes the KV cache legal: caching K/V changes
NOTHING about the output. Your cached loop must produce byte-identical token
ids to Module 1's naive loop. If it doesn't, your cache is lying to the model
— the test will catch it.

Fill in `kv_cache_generate_ex`.
Check yourself:   uv run pytest 02-kv-cache/test_exercise.py -q
Reference (after you've tried): bench/models.py::kv_cache_generate

Bonus (unlocks the Module 6 conversation): implement `kv_bytes_ex` — the
formula for how big the cache is. The test pins real model configs.
"""
from __future__ import annotations


def kv_cache_generate_ex(model, prompt_ids, new_tokens: int):
    """Greedy decode with a KV cache. Return ids [1, n_prompt+new_tokens].

    Shape of the loop:
      1. PREFILL: one forward over the whole prompt with use_cache=True.
         Grab `past_key_values` from the output — that's the cache.
      2. DECODE: each step, forward ONLY the newest token, passing
         past_key_values=<cache>; the model attends over the cache internally.
         Update the cache from each output.
    """
    import torch

    with torch.no_grad():
        # PREFILL: one forward over the whole prompt. The model returns
        # past_key_values — every layer's K and V for every prompt position.
        # This is the only step that ever sees more than one token.
        out = model(prompt_ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        pieces = [prompt_ids, nxt]
        # DECODE: feed ONLY the newest token. The model computes Q/K/V for
        # that single position, appends its K/V to the cache, and attends
        # over cache + new token. Per-step cost drops from O(n) to O(1)
        # token-forwards — the O(n^2) -> O(n) win this module measures.
        for _ in range(new_tokens - 1):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values          # cache grew by one position
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            pieces.append(nxt)
        return torch.cat(pieces, dim=1)


def kv_bytes_ex(layers: int, n_kv_heads: int, head_dim: int, seq_len: int,
                batch: int = 1, dtype_bytes: int = 2) -> int:
    """Total bytes held by a KV cache. (Why the leading factor of 2?)"""
    # 2 = one tensor for K, one for V (NOT the dtype width — that's dtype_bytes).
    # Note it scales with n_KV_heads, not query heads: that's the lever GQA pulls.
    return 2 * layers * n_kv_heads * head_dim * seq_len * batch * dtype_bytes
