"""Exercise 1 — write the naive greedy decode loop yourself.

Fill in `naive_generate_ex`. Rules:
  * no KV cache (`use_cache=False`) — re-forward the whole sequence each step
  * greedy decoding (argmax over the last position's logits)
  * return the full sequence including the prompt

Check yourself:   uv run pytest 01-naive-baseline/test_exercise.py -q
Reference (after you've tried): bench/models.py::naive_generate
"""
from __future__ import annotations


def naive_generate_ex(model, prompt_ids, new_tokens: int):
    """Generate `new_tokens` greedily. Return ids tensor [1, n_prompt+new_tokens].

    Hints:
      model(seq, use_cache=False).logits has shape [batch, seq_len, vocab] —
      which position's logits predict the next token?
      torch.cat([seq, next_id], dim=1) grows the sequence.
    """
    import torch

    seq = prompt_ids.clone()
    with torch.no_grad():                       # inference only — no autograd graph
        for _ in range(new_tokens):
            # No cache: the model re-processes the ENTIRE sequence every step.
            # Step i costs O(prompt+i) — total work is quadratic in output length.
            out = model(seq, use_cache=False)
            # logits is [batch, seq_len, vocab]. Only the LAST position's row
            # predicts the next token; the other seq_len-1 rows are recomputed
            # each step just to be thrown away. That waste is what Module 2 fixes.
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)  # grow the sequence by one id
    return seq
