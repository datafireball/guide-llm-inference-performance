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
    k = proposed.shape[0]
    # Positions where draft and target disagree. Only the FIRST one matters:
    # everything after it was conditioned on a token the target rejected, so
    # the target's own argmaxes there are invalid too.
    mismatch = (proposed != target_argmax[:k]).nonzero()
    n_accept = int(mismatch[0]) if len(mismatch) else k
    # The verify pass already computed the target's choice at the failure
    # point (or, if the caller passed k+1 argmaxes, the continuation after a
    # full accept) — emitting it is free and guarantees >=1 token per pass.
    bonus = target_argmax[n_accept] if n_accept < target_argmax.shape[0] else None
    return n_accept, bonus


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
    seq = prompt_ids.clone()
    goal = prompt_ids.shape[1] + new_tokens
    with torch.no_grad():
        while seq.shape[1] < goal:
            # 1. DRAFT: k cheap autoregressive greedy steps.
            drafted = seq
            for _ in range(k):
                nxt = draft(drafted).logits[:, -1, :].argmax(-1, keepdim=True)
                drafted = torch.cat([drafted, nxt], dim=1)
            proposals = drafted[:, seq.shape[1]:]            # [1, k]

            # 2. VERIFY: ONE target forward over seq + all k proposals.
            #    Causality makes this legal: logits at position j depend only
            #    on tokens <= j, so a single pass yields what the target
            #    would have said at every proposal position.
            logits = target(drafted).logits                  # [1, s+k, vocab]
            s = seq.shape[1]
            # logits[s-1+i] predict position s+i. Taking s-1 .. s-1+k gives
            # k+1 argmaxes: one to check each proposal, plus the target's
            # continuation if all k survive (the "free" bonus token).
            target_argmax = logits[0, s - 1: s + k, :].argmax(-1)

            # 3. ACCEPT: longest agreeing prefix + one target token. Every
            #    emitted token is exactly what target-alone greedy would
            #    emit, so output is bit-identical — only latency changes.
            n_accept, bonus = accept_rule(proposals[0], target_argmax)
            seq = torch.cat([seq, proposals[:, :n_accept],
                             bonus.view(1, 1)], dim=1)
    return seq
