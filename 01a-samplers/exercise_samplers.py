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
    return logits.argmax(dim=-1)


def temperature(logits: torch.Tensor, t: float) -> torch.Tensor:
    """Scale logits by temperature t > 0. (Why logits, not probs? Q1.)"""
    # Dividing LOGITS by t and re-softmaxing is p_i^(1/t) renormalized —
    # a proper power-law reshaping. Scaling probabilities directly would
    # break normalization and (after renorm) do nothing at all.
    return logits / t


def top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k highest logits, set the rest to -inf.
    Hint: torch.topk gives you the k-th value; compare against it."""
    # topk(...).values[-1] is the k-th largest logit. Anything strictly below
    # it dies. Ties AT the threshold survive — same rule as HF's TopKLogitsWarper.
    kth = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus: keep the SMALLEST set of tokens whose cumulative probability
    reaches p; -inf the rest. The token that crosses the threshold is KEPT.

    Hint: sort descending, softmax, cumsum. A token is dropped when the
    cumulative probability BEFORE it already reached p. Then scatter the
    keep/drop decision back to unsorted positions."""
    # Sort ASCENDING and drop tokens whose tail mass (their prob plus every-
    # thing weaker) is <= 1-p. Algebraically identical to "keep tokens until
    # cumulative-from-the-top reaches p, including the one that crosses" —
    # but summing from the tail matches HF's TopPLogitsWarper bit-for-bit,
    # where a top-down cumsum can disagree by a few tokens deep in the tail
    # (50k tiny floats accumulate different rounding in each direction).
    sorted_logits, sorted_idx = torch.sort(logits, descending=False)
    cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    drop_sorted = cum <= (1 - p)
    drop_sorted[-1] = False  # never drop the argmax, even for tiny p
    # The decision was made in sorted order; scatter it back to vocab order.
    drop = torch.empty_like(drop_sorted).scatter(-1, sorted_idx, drop_sorted)
    return logits.masked_fill(drop, float("-inf"))


def min_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep tokens whose probability >= p * max probability; -inf the rest."""
    # The threshold SCALES with the model's confidence: a peaked distribution
    # prunes hard, a flat one stays diverse — the property top-p lacks.
    probs = torch.softmax(logits, dim=-1)
    return logits.masked_fill(probs < p * probs.max(), float("-inf"))


def sample(logits: torch.Tensor, t: float = 1.0, k: int = 0,
           p: float = 1.0, generator=None) -> torch.Tensor:
    """Compose: temperature -> top-k -> top-p -> multinomial draw.
    (The HF order. k=0 / p=1.0 mean 'disabled'.)"""
    x = temperature(logits, t)
    if k > 0:
        x = top_k(x, k)
    if p < 1.0:
        x = top_p(x, p)
    # softmax turns the -inf'd tokens into exact zeros, so multinomial can
    # never draw a filtered token.
    probs = torch.softmax(x, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
