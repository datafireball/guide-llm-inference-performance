"""Module 4a reference kernels — read AFTER attempting exercise_triton.py.

Three rungs, each one idea:
  add_kernel      — the Triton programming model (program ids, blocks, masks)
  softmax_kernel  — kernel FUSION: one HBM round-trip instead of four
  fa_forward      — FlashAttention: tiling + ONLINE SOFTMAX so the [N, N]
                    score matrix never exists in HBM. This is the actual
                    algorithm from Dao et al., minus dtype/pipelining tricks.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# ------------------------------------------------------------------ #
# Rung 1 — vector add: the programming model
# ------------------------------------------------------------------ #
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs,
             tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask),
             mask=mask)


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 1024),)
    add_kernel[grid](x, y, out, x.numel(), BLOCK=1024)
    return out


# ------------------------------------------------------------------ #
# Rung 2 — fused row softmax: why fusion moves fewer bytes
# eager softmax = max + sub + exp + sum + div = 5 kernels, each reading and
# writing the full tensor. Fused: read once, write once.
# ------------------------------------------------------------------ #
@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=float("-inf"))
    x = x - tl.max(x, axis=0)              # numerical safety
    num = tl.exp(x)
    tl.store(out_ptr + row * stride + offs, num / tl.sum(num, axis=0), mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty_like(x)
    softmax_kernel[(rows,)](x, out, cols, x.stride(0),
                            BLOCK=triton.next_power_of_2(cols))
    return out


# ------------------------------------------------------------------ #
# Rung 3 — FlashAttention forward (FA2-style, simplified)
# One program handles BLOCK_M query rows of one (batch*head); it marches
# down the key dimension in BLOCK_N tiles keeping three running stats:
#   m_i  — running max of scores seen so far        [BLOCK_M]
#   l_i  — running sum of exp(scores - m_i)         [BLOCK_M]
#   acc  — running (unnormalized) weighted V sum    [BLOCK_M, D]
# When a new tile raises the max, PREVIOUS work is rescaled by
# alpha = exp(m_old - m_new). That rescaling IS the online softmax — the
# reason the full [N, N] matrix never needs to exist.
# ------------------------------------------------------------------ #
@triton.jit
def fa_fwd_kernel(Q, K, V, O, sm_scale,
                  stride_qh, stride_qm,
                  stride_kh, stride_kn,
                  stride_vh, stride_vn,
                  stride_oh, stride_om,
                  N_CTX, HEAD_DIM: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  CAUSAL: tl.constexpr):
    start_m = tl.program_id(0)
    head = tl.program_id(1)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q + head * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
                mask=offs_m[:, None] < N_CTX, other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    hi = (start_m + 1) * BLOCK_M if CAUSAL else N_CTX
    for start_n in range(0, hi, BLOCK_N):
        curr_n = start_n + offs_n
        k = tl.load(K + head * stride_kh + curr_n[:, None] * stride_kn + offs_d[None, :],
                    mask=curr_n[:, None] < N_CTX, other=0.0)
        v = tl.load(V + head * stride_vh + curr_n[:, None] * stride_vn + offs_d[None, :],
                    mask=curr_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k)) * sm_scale                     # [M, N] tile
        qk = tl.where(curr_n[None, :] < N_CTX, qk, float("-inf"))
        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= curr_n[None, :], qk, float("-inf"))

        # ---- the online-softmax update (the four lines that matter) ----
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)                # rescale factor for the past
        p = tl.exp(qk - m_new[:, None])            # this tile's weights
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
        # ----------------------------------------------------------------

    acc = acc / l_i[:, None]
    tl.store(O + head * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def fa_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               causal: bool = False) -> torch.Tensor:
    """q/k/v: [batch*heads, seq, head_dim] (contiguous). fp16/fp32."""
    H, N, D = q.shape
    o = torch.empty_like(q)
    BLOCK_M, BLOCK_N = 64, 64
    grid = (triton.cdiv(N, BLOCK_M), H)
    fa_fwd_kernel[grid](
        q, k, v, o, 1.0 / D**0.5,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        v.stride(0), v.stride(1), o.stride(0), o.stride(1),
        N, HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CAUSAL=causal)
    return o
