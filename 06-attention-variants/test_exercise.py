"""Gates for exercise_gqa.py."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exercise_gqa import gqa_attention  # noqa: E402


@pytest.mark.parametrize("hq,hkv", [(8, 8), (8, 2), (8, 1)])
def test_matches_sdpa_reference(hq, hkv):
    torch.manual_seed(0)
    B, Tq, Tk, D = 2, 5, 11, 16
    q = torch.randn(B, hq, Tq, D)
    k = torch.randn(B, hkv, Tk, D)
    v = torch.randn(B, hkv, Tk, D)
    ref = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    torch.testing.assert_close(gqa_attention(q, k, v), ref,
                               atol=1e-5, rtol=1e-4)


def test_no_materialized_repeat():
    """Peak memory must not scale with the group factor. A repeat_interleave
    of K/V for group=8 would allocate ~8x the K tensor; catch it."""
    B, Tk, D = 1, 4096, 64
    q = torch.randn(B, 32, 1, D)
    k = torch.randn(B, 4, Tk, D)
    v = torch.randn(B, 4, Tk, D)
    import tracemalloc

    tracemalloc.start()
    gqa_attention(q, k, v)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    kv_bytes = k.numel() * 4 * 2
    assert peak < 6 * kv_bytes, (
        f"peak {peak / 2**20:.1f} MB suggests K/V were materialized "
        f"group-times over — use expand/view, not repeat")
