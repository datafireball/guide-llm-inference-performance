"""Exercise 5 — implement int8 absmax quantization yourself.

Weight-only quantization is two functions and an error analysis. Once you've
written them, GPTQ/AWQ/NF4 are refinements of a thing you own: better ways to
pick the scale, group it, or shape the grid.

Check yourself:   uv run pytest 05-quantization/test_exercise.py -q
"""
from __future__ import annotations

import torch


def quantize_absmax(w: torch.Tensor, n_bits: int = 8):
    """Per-ROW absmax symmetric quantization.

    Returns (q, scale):
      scale [rows, 1] = absmax(row) / (2**(n_bits-1) - 1)
      q     [rows, cols] int8 = round(w / scale), clamped to the grid

    Per-row (not per-tensor) because one outlier row would otherwise cost
    every other row its precision — the insight behind LLM.int8's outlier
    handling and AWQ's activation-aware scaling.
    """
    qmax = 2 ** (n_bits - 1) - 1                     # 127 for int8, 7 for int4
    # amax over dim=1 with keepdim gives [rows, 1] — each row gets its OWN
    # scale, so an outlier row only wastes its own grid, not everyone's.
    scale = w.abs().amax(dim=1, keepdim=True) / qmax
    # round-to-nearest onto the integer grid; clamp to the symmetric range
    # [-qmax, qmax] (we sacrifice -128 to keep zero exactly representable).
    q = torch.round(w / scale).clamp(-qmax, qmax).to(torch.int8)
    return q, scale


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # Broadcasting [rows, 1] over columns undoes the per-row scaling.
    return q.to(scale.dtype) * scale


def quant_matmul_error(w: torch.Tensor, x: torch.Tensor, n_bits: int = 8) -> float:
    """Relative Frobenius error of (dequant(quant(w)) @ x) vs (w @ x).
    This is the number that decides whether a quant scheme ships."""
    # Measure error on the OUTPUT of the matmul, not on the weights — the
    # activations decide which weight errors actually matter downstream.
    q, scale = quantize_absmax(w, n_bits)
    ref = w @ x
    return ((dequantize(q, scale) @ x - ref).norm() / ref.norm()).item()
