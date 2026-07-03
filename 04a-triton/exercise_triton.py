"""Exercise 4a — write the two kernels that matter.

Part A: fused softmax — your first real kernel (the fusion idea).
Part B: the FlashAttention online-softmax update — the four lines that made
        long context economically possible. The scaffolding (loads, strides,
        loop) is given; you write the math that keeps softmax correct while
        the [N, N] matrix never exists.

Check yourself:   uv run pytest 04a-triton/test_triton.py -q
Reference (after a real attempt): kernels.py
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# ------------------------------------------------------------------ #
# Part A — fused row softmax
# ------------------------------------------------------------------ #
@triton.jit
def softmax_kernel_ex(x_ptr, out_ptr, n_cols, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    # Load with other=-inf so masked lanes contribute exp(-inf)=0 to the sum
    # and can never win the max — they're mathematically invisible.
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=float("-inf"))
    # Subtract the row max first: exp(88.7) overflows fp32, but softmax is
    # shift-invariant, so exp(x - max) is exact AND safe (all args <= 0).
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    # One HBM read + one write for the whole 5-op chain — that's the fusion win.
    tl.store(out_ptr + row * stride + offs, num / tl.sum(num, axis=0), mask=mask)


def softmax_ex(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty_like(x)
    softmax_kernel_ex[(rows,)](x, out, cols, x.stride(0),
                               BLOCK=triton.next_power_of_2(cols))
    return out


# ------------------------------------------------------------------ #
# Part B — FlashAttention forward: fill in the online-softmax update
# ------------------------------------------------------------------ #
@triton.jit
def fa_fwd_kernel_ex(Q, K, V, O, sm_scale,
                     stride_qh, stride_qm, stride_kh, stride_kn,
                     stride_vh, stride_vn, stride_oh, stride_om,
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

    # running state — the whole trick lives in how these three update
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)   # running max
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                 # running denom
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)       # running numer @ V

    hi = (start_m + 1) * BLOCK_M if CAUSAL else N_CTX
    for start_n in range(0, hi, BLOCK_N):
        curr_n = start_n + offs_n
        k = tl.load(K + head * stride_kh + curr_n[:, None] * stride_kn + offs_d[None, :],
                    mask=curr_n[:, None] < N_CTX, other=0.0)
        v = tl.load(V + head * stride_vh + curr_n[:, None] * stride_vn + offs_d[None, :],
                    mask=curr_n[:, None] < N_CTX, other=0.0)

        qk = tl.dot(q, tl.trans(k)) * sm_scale
        qk = tl.where(curr_n[None, :] < N_CTX, qk, float("-inf"))
        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= curr_n[None, :], qk, float("-inf"))

        # ---- YOUR FOUR-ISH LINES ----------------------------------------
        # new running max  m_new  from m_i and this tile's row maxes
        # alpha = exp(m_i - m_new)          <- rescales EVERYTHING already
        #                                      accumulated (acc and l_i)
        # p = exp(qk - m_new[:, None])      <- this tile's unnormalized weights
        # update acc (rescale old + p @ v), l_i (rescale old + row-sum p), m_i
        #
        # Derive it on paper first: softmax(x) computed in chunks, where each
        # chunk may raise the max. If you can write these lines from memory,
        # you understand FlashAttention better than most people who cite it.
        #
        # Everything accumulated so far was scaled by exp(-m_i). If this tile
        # raises the max to m_new, the old terms are too big by
        # exp(m_i - m_new) = alpha < 1 — multiply acc and l_i by alpha and the
        # running sums are as if we'd known m_new from the start. That single
        # rescale is why the [N, N] matrix never has to exist.
        m_new = tl.maximum(m_i, tl.max(qk, 1))     # per-row max incl. this tile
        alpha = tl.exp(m_i - m_new)                # correction for the past
        p = tl.exp(qk - m_new[:, None])            # tile's unnormalized weights
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)           # denominator, same rescale
        m_i = m_new
        # ------------------------------------------------------------------

    acc = acc / l_i[:, None]
    tl.store(O + head * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def fa_forward_ex(q, k, v, causal: bool = False) -> torch.Tensor:
    H, N, D = q.shape
    o = torch.empty_like(q)
    BLOCK_M = BLOCK_N = 64
    grid = (triton.cdiv(N, BLOCK_M), H)
    fa_fwd_kernel_ex[grid](
        q, k, v, o, 1.0 / D**0.5,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        v.stride(0), v.stride(1), o.stride(0), o.stride(1),
        N, HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CAUSAL=causal)
    return o
