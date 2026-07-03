"""Correctness + address-stability gates for exercise_static_cache.py."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exercise_static_cache import StaticKVCache  # noqa: E402

B, H, MAX, D = 1, 4, 32, 16


def _random_steps(n_steps, t=1):
    torch.manual_seed(0)
    return [(torch.randn(B, H, t, D), torch.randn(B, H, t, D)) for _ in range(n_steps)]


def test_matches_torch_cat():
    cache = StaticKVCache(B, H, MAX, D)
    ks, vs = [], []
    pos = 0
    for k_new, v_new in _random_steps(10):
        cache.update(k_new, v_new, pos)
        ks.append(k_new); vs.append(v_new)
        pos += k_new.shape[2]
    k_ref = torch.cat(ks, dim=2)
    v_ref = torch.cat(vs, dim=2)
    k_got, v_got = cache.view(pos)
    assert k_got.shape == k_ref.shape
    assert torch.equal(k_got, k_ref) and torch.equal(v_got, v_ref)


def test_prefill_then_decode():
    """Realistic pattern: one multi-token prefill write, then 1-token writes."""
    cache = StaticKVCache(B, H, MAX, D)
    (k0, v0), = _random_steps(1, t=7)          # prefill 7 positions at once
    cache.update(k0, v0, 0)
    (k1, v1), = _random_steps(1, t=1)
    cache.update(k1, v1, 7)
    k, v = cache.view(8)
    assert torch.equal(k[:, :, :7], k0) and torch.equal(k[:, :, 7:8], k1)


def test_address_never_changes():
    """THE CUDA-graphs property. torch.cat cannot pass this test."""
    cache = StaticKVCache(B, H, MAX, D)
    ptr_k, ptr_v = cache.k.data_ptr(), cache.v.data_ptr()
    pos = 0
    for k_new, v_new in _random_steps(MAX):
        cache.update(k_new, v_new, pos)
        pos += 1
        assert cache.k.data_ptr() == ptr_k, "K buffer was reallocated"
        assert cache.v.data_ptr() == ptr_v, "V buffer was reallocated"


def test_views_not_copies():
    cache = StaticKVCache(B, H, MAX, D)
    (k0, v0), = _random_steps(1, t=4)
    cache.update(k0, v0, 0)
    k, _ = cache.view(4)
    assert k.data_ptr() == cache.k.data_ptr(), "view() must not copy"
