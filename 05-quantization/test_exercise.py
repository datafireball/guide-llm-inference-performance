"""Gates for exercise_quant.py — on a REAL weight matrix (distilgpt2's lm
head), because synthetic gaussians hide the outlier problem entirely."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exercise_quant import quantize_absmax, dequantize, quant_matmul_error  # noqa: E402


@pytest.fixture(scope="module")
def real_weight():
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained("distilgpt2")
    return m.transformer.h[0].mlp.c_fc.weight.detach().T.contiguous()  # [3072, 768]


def test_grid_and_dtype(real_weight):
    q, scale = quantize_absmax(real_weight)
    assert q.dtype == torch.int8
    assert q.max() <= 127 and q.min() >= -127
    assert scale.shape == (real_weight.shape[0], 1)


def test_roundtrip_error_small(real_weight):
    # Correct per-row int8 absmax lands at ~0.0097 on this matrix (that IS
    # the quantization-noise floor: step/sqrt(12) vs the row RMS); a wrong
    # scale or per-tensor scheme lands 10-40x higher.
    q, scale = quantize_absmax(real_weight)
    rel = (dequantize(q, scale) - real_weight).norm() / real_weight.norm()
    assert rel < 0.012, f"int8 roundtrip rel error {rel:.4f} — scale wrong?"


def test_per_row_beats_per_tensor(real_weight):
    """Plant one outlier row; per-row scales must contain the damage."""
    w = real_weight.clone()
    w[0] *= 60.0
    q, scale = quantize_absmax(w)
    rest = (dequantize(q, scale)[1:] - w[1:]).norm() / w[1:].norm()
    # Per-row scales: ~0.0096 (the outlier stays in its own row). One global
    # scale: ~0.43 — a 44x degradation of every innocent row.
    assert rest < 0.012, "an outlier in row 0 degraded OTHER rows -> " \
                         "you're using one global scale"


def test_matmul_error_grows_as_bits_shrink(real_weight):
    x = torch.randn(real_weight.shape[1], 64)
    e8 = quant_matmul_error(real_weight, x, 8)
    e4 = quant_matmul_error(real_weight, x, 4)
    # Measured with a correct implementation: e8 ~ 0.0097, e4 ~ 0.167 —
    # each bit removed roughly doubles the grid step, so 4 fewer bits
    # costs ~16x the error.
    assert e8 < 0.02 < e4, f"expected e8 < 2% < e4, got {e8:.4f}, {e4:.4f}"
    assert e4 < 0.2
