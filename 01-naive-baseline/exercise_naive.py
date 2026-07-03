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
    import torch  # noqa: F401

    raise NotImplementedError("your turn: ~6 lines")
