"""Gates for exercise_samplers.py — checked against HF's production
LogitsProcessors on real GPT-2 logits, not toy vectors."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exercise_samplers import greedy, temperature, top_k, top_p, min_p, sample  # noqa: E402


@pytest.fixture(scope="module")
def real_logits():
    """Real logits from distilgpt2 — the shapes and skew that matter."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("distilgpt2")
    model = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
    ids = tok("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        return model(ids).logits[0, -1]          # [50257]


def test_greedy(real_logits):
    assert greedy(real_logits).item() == real_logits.argmax().item()


def test_temperature_limits(real_logits):
    warm = torch.softmax(temperature(real_logits, 2.0), -1)
    cold = torch.softmax(temperature(real_logits, 0.5), -1)
    base = torch.softmax(real_logits, -1)
    assert warm.max() < base.max() < cold.max(), "T>1 flattens, T<1 sharpens"
    assert temperature(real_logits, 1.0).allclose(real_logits)


def test_top_k_matches_hf(real_logits):
    from transformers.generation.logits_process import TopKLogitsWarper

    for k in (1, 5, 50):
        ref = TopKLogitsWarper(top_k=k)(None, real_logits[None].clone())[0]
        got = top_k(real_logits, k)
        assert torch.equal(got.isinf(), ref.isinf()), f"k={k}: kept set differs"
        assert torch.equal(got[~got.isinf()], ref[~ref.isinf()])


def test_top_p_matches_hf(real_logits):
    from transformers.generation.logits_process import TopPLogitsWarper

    for p in (0.1, 0.5, 0.9, 0.99):
        ref = TopPLogitsWarper(top_p=p)(None, real_logits[None].clone())[0]
        got = top_p(real_logits, p)
        assert torch.equal(got.isinf(), ref.isinf()), f"p={p}: nucleus differs"


def test_min_p_matches_hf(real_logits):
    from transformers.generation.logits_process import MinPLogitsWarper

    for p in (0.02, 0.1, 0.5):
        ref = MinPLogitsWarper(min_p=p)(None, real_logits[None].clone())[0]
        got = min_p(real_logits, p)
        assert torch.equal(got.isinf(), ref.isinf()), f"min_p={p}: kept set differs"


def test_sample_respects_filters(real_logits):
    g = torch.Generator().manual_seed(0)
    allowed = (~top_k(real_logits, 5).isinf()).nonzero().flatten().tolist()
    for _ in range(64):
        tok_id = sample(real_logits, t=0.8, k=5, generator=g)
        assert tok_id.item() in allowed, "sampled a token top-k should have removed"
