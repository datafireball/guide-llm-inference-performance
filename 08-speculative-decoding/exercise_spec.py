"""Exercise 8 — implement the speculative acceptance rule.

The entire trick is one function: given the draft's k proposals and the
target's argmax at each of those positions (from ONE batched verify pass),
decide what survives. Get it right and speculative output is bit-identical
to running the target alone — that's tested.

Check yourself:   uv run pytest 08-speculative-decoding/test_exercise.py -q
"""
from __future__ import annotations

import torch


def accept_rule(proposed: torch.Tensor, target_argmax: torch.Tensor):
    """Greedy speculative acceptance.

    proposed      [k]  — draft's tokens
    target_argmax [k]  — what the target would emit at each position
                         (position i conditioned on proposals < i)

    Returns (n_accept, bonus):
      n_accept — length of the longest prefix where they agree
      bonus    — the target's token at the first disagreement (or the k-th
                 continuation if all k agreed). ALWAYS emitted: this is why
                 even total rejection still yields one target-quality token.
    """
    raise NotImplementedError("~5 lines")


def speculative_decode(draft, target, prompt_ids: torch.Tensor, k: int,
                       new_tokens: int) -> torch.Tensor:
    """Full greedy spec-decode loop using accept_rule. Return ids
    [1, n_prompt + >=new_tokens] (overshoot is fine; caller trims).

    Loop shape (no KV cache — clarity first, Module 2 taught you the cache):
      1. draft proposes k tokens autoregressively
      2. ONE target forward over [seq + proposals]; argmax at the k positions
         that check each proposal (careful: logits at index seq_len-1+i
         predict position seq_len+i)
      3. accept_rule -> extend seq with accepted + bonus
    """
    raise NotImplementedError("~15 lines")
