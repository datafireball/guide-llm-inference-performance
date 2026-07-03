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
    raise NotImplementedError("~3 lines")


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("one line")


def quant_matmul_error(w: torch.Tensor, x: torch.Tensor, n_bits: int = 8) -> float:
    """Relative Frobenius error of (dequant(quant(w)) @ x) vs (w @ x).
    This is the number that decides whether a quant scheme ships."""
    raise NotImplementedError("~3 lines")
