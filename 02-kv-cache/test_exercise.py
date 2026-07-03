"""Correctness gates for exercise_kv_cache.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exercise_kv_cache import kv_cache_generate_ex, kv_bytes_ex  # noqa: E402


@pytest.fixture(scope="module")
def model_and_prompt():
    from bench.models import load_hf_model

    model, tok, device = load_hf_model("distilgpt2", device="cpu")
    ids = tok("The quick brown fox", return_tensors="pt").input_ids
    return model, ids


def test_cache_changes_nothing(model_and_prompt):
    """THE property: cached and naive decode must be token-identical."""
    from bench.models import naive_generate

    model, prompt_ids = model_and_prompt
    ref = naive_generate(model, prompt_ids, new_tokens=16)["ids"]
    got = kv_cache_generate_ex(model, prompt_ids, new_tokens=16)
    assert got.shape == ref.shape
    assert (got == ref).all(), (
        "cached decode diverged from naive decode — the cache is feeding the "
        "model different K/V than a full recompute would"
    )


def test_kv_bytes_llama3_8b():
    # 2 (K and V) * 32 layers * 8 KV heads * 128 head_dim * 4096 seq * fp16
    assert kv_bytes_ex(32, 8, 128, 4096, batch=1, dtype_bytes=2) == 536_870_912  # 512 MiB


def test_kv_bytes_gqa_shrink():
    """GQA with 8 KV heads instead of MHA's 32 must shrink the cache 4x."""
    mha = kv_bytes_ex(32, 32, 128, 4096)
    gqa = kv_bytes_ex(32, 8, 128, 4096)
    assert mha == 4 * gqa
