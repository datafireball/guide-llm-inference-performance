"""Gates for exercise_triton.py — verified against torch/SDPA ground truth.
Set REF=1 to run the same gates against the reference kernels.py instead.
"""
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

if os.environ.get("REF"):
    from kernels import softmax as softmax_ex, fa_forward as fa_forward_ex
else:
    from exercise_triton import softmax_ex, fa_forward_ex  # noqa: F401


@cuda
@pytest.mark.parametrize("rows,cols", [(8, 128), (32, 1000), (4, 50257)])
def test_softmax_matches_torch(rows, cols):
    x = torch.randn(rows, cols, device="cuda")
    torch.testing.assert_close(softmax_ex(x), torch.softmax(x, -1),
                               atol=1e-5, rtol=1e-4)


@cuda
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("N", [128, 1024])
def test_flash_matches_sdpa(causal, N):
    torch.manual_seed(0)
    H, D = 8, 64
    q, k, v = (torch.randn(H, N, D, device="cuda", dtype=torch.float16)
               for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(
        q[None], k[None], v[None], is_causal=causal)[0]
    got = fa_forward_ex(q, k, v, causal=causal)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=1e-2)


@cuda
def test_flash_survives_long_context_where_math_ooms():
    """The point of the algorithm: N=16384 would need a 16k x 16k score
    matrix per head in naive attention (~4 GB fp16 for 8 heads); the tiled
    kernel needs O(N) memory and just... runs."""
    H, N, D = 8, 16384, 64
    q, k, v = (torch.randn(H, N, D, device="cuda", dtype=torch.float16)
               for _ in range(3))
    out = fa_forward_ex(q, k, v, causal=True)
    assert out.shape == (H, N, D) and not out.isnan().any()
