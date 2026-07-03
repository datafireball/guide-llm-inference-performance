"""Gates for exercise_spec.py. The killer test is the last one: speculative
output must be IDENTICAL to the target decoding alone — if it isn't, your
speedup is a quality regression wearing a trenchcoat."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exercise_spec import accept_rule, speculative_decode  # noqa: E402


def t(*xs):
    return torch.tensor(xs)


def test_accept_rule_cases():
    # all agree -> accept k, bonus is the continuation (target's k-th entry)
    n, bonus = accept_rule(t(5, 6, 7), t(5, 6, 7))
    assert n == 3
    # first disagreement at i=1 -> accept 1, bonus = target's token there
    n, bonus = accept_rule(t(5, 9, 7), t(5, 6, 7))
    assert (n, int(bonus)) == (1, 6)
    # immediate disagreement -> accept 0, but STILL emit target's token
    n, bonus = accept_rule(t(9, 9, 9), t(5, 6, 7))
    assert (n, int(bonus)) == (0, 5)


@pytest.fixture(scope="module")
def models():
    from bench.models import load_hf_model

    target, tok, _ = load_hf_model("gpt2", device="cpu")
    draft, _, _ = load_hf_model("distilgpt2", device="cpu")
    return draft, target, tok


def test_output_identical_to_target_alone(models):
    from bench.models import naive_generate

    draft, target, tok = models
    ids = tok("The speed of light in a vacuum", return_tensors="pt").input_ids
    n_new = 12
    ref = naive_generate(target, ids, n_new)["ids"][0, : ids.shape[1] + n_new]
    got = speculative_decode(draft, target, ids, k=3,
                             new_tokens=n_new)[0, : ids.shape[1] + n_new]
    assert torch.equal(got, ref), (
        "speculative output != target-alone output — acceptance rule or "
        "verify-position indexing is off by one")
