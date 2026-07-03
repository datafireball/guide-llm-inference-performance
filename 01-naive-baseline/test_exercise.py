"""Correctness gate for exercise_naive.py — must match the reference exactly
(greedy decoding is deterministic, so equality is the right bar, not closeness)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exercise_naive import naive_generate_ex  # noqa: E402


@pytest.fixture(scope="module")
def model_and_prompt():
    from bench.models import load_hf_model

    model, tok, device = load_hf_model("distilgpt2", device="cpu")
    ids = tok("The quick brown fox", return_tensors="pt").input_ids
    return model, ids


def test_matches_reference(model_and_prompt):
    from bench.models import naive_generate

    model, prompt_ids = model_and_prompt
    ref = naive_generate(model, prompt_ids, new_tokens=16)["ids"]
    got = naive_generate_ex(model, prompt_ids, new_tokens=16)
    assert got.shape == ref.shape, f"shape {tuple(got.shape)} != {tuple(ref.shape)}"
    assert (got == ref).all(), "token ids diverge from the reference greedy decode"


def test_prompt_preserved(model_and_prompt):
    model, prompt_ids = model_and_prompt
    got = naive_generate_ex(model, prompt_ids, new_tokens=4)
    n = prompt_ids.shape[1]
    assert (got[:, :n] == prompt_ids).all(), "output must start with the prompt"
