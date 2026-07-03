"""Exercise 1a — implement the five samplers every engine ships.

Contract for the filter functions (top_k / top_p / min_p): return a COPY of
`logits` with rejected tokens set to -inf, keeping the surviving logits
untouched. (That's how HF's LogitsProcessors compose, and it's what the tests
check you against.)

Check yourself:   uv run pytest 01a-samplers/test_exercise.py -q
"""
from __future__ import annotations

import torch


def greedy(logits: torch.Tensor) -> torch.Tensor:
    """[vocab] -> scalar token id."""
    raise NotImplementedError("one line")


def temperature(logits: torch.Tensor, t: float) -> torch.Tensor:
    """Scale logits by temperature t > 0. (Why logits, not probs? Q1.)"""
    raise NotImplementedError("one line")


def top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k highest logits, set the rest to -inf.
    Hint: torch.topk gives you the k-th value; compare against it."""
    raise NotImplementedError("~3 lines")


def top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus: keep the SMALLEST set of tokens whose cumulative probability
    reaches p; -inf the rest. The token that crosses the threshold is KEPT.

    Hint: sort descending, softmax, cumsum. A token is dropped when the
    cumulative probability BEFORE it already reached p. Then scatter the
    keep/drop decision back to unsorted positions."""
    raise NotImplementedError("~6 lines")


def min_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep tokens whose probability >= p * max probability; -inf the rest."""
    raise NotImplementedError("~3 lines")


def sample(logits: torch.Tensor, t: float = 1.0, k: int = 0,
           p: float = 1.0, generator=None) -> torch.Tensor:
    """Compose: temperature -> top-k -> top-p -> multinomial draw.
    (The HF order. k=0 / p=1.0 mean 'disabled'.)"""
    raise NotImplementedError("~6 lines")
