"""GPT-2 from scratch, sized for reading, correct enough to verify.

Why reimplement GPT-2 when transformers has one? Because paged attention
needs to OWN the attention call — gather K/V through a block table instead
of slicing a contiguous cache — and you can't reach into HF's fused paths.
~120 lines buys full control of the memory layout.

Loads real `gpt2` weights from HF; test_toy_engine.py asserts our logits
match transformers' to fp16 tolerance before anything else is trusted.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln_1 = nn.LayerNorm(d)
        self.attn_qkv = nn.Linear(d, 3 * d)
        self.attn_proj = nn.Linear(d, d)
        self.ln_2 = nn.LayerNorm(d)
        self.mlp_fc = nn.Linear(d, 4 * d)
        self.mlp_proj = nn.Linear(4 * d, d)

    def qkv(self, x: torch.Tensor):
        """[B, T, d] -> q, k, v each [B, n_heads, T, head_dim]."""
        B, T, d = x.shape
        q, k, v = self.attn_qkv(self.ln_1(x)).split(d, dim=2)
        shape = (B, T, self.n_heads, self.head_dim)
        return (t.view(shape).transpose(1, 2) for t in (q, k, v))

    def finish_attn(self, x: torch.Tensor, attn_out: torch.Tensor):
        """attn_out [B, H, T, hd] -> residual add + MLP."""
        B, H, T, hd = attn_out.shape
        y = attn_out.transpose(1, 2).reshape(B, T, H * hd)
        x = x + self.attn_proj(y)
        h = self.ln_2(x)
        x = x + self.mlp_proj(F.gelu(self.mlp_fc(h), approximate="tanh"))
        return x


class MinimalGPT2(nn.Module):
    def __init__(self, vocab=50257, ctx=1024, d=768, n_layers=12, n_heads=12):
        super().__init__()
        self.ctx, self.d, self.n_layers, self.n_heads = ctx, d, n_layers, n_heads
        self.head_dim = d // n_heads
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, n_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)

    # ------------------------------------------------------------------ #
    # plain contiguous-cache forward (used for prefill and for the
    # equivalence test against transformers)
    # ------------------------------------------------------------------ #
    def forward(self, ids: torch.Tensor, pos_offset: int = 0,
                kv_writer=None) -> torch.Tensor:
        """ids [B, T] -> logits [B, T, vocab].

        kv_writer: optional callback (layer_idx, k, v) -> None used by the
        paged engine to persist this forward's K/V into block storage.
        """
        B, T = ids.shape
        pos = torch.arange(pos_offset, pos_offset + T, device=ids.device)
        x = self.wte(ids) + self.wpe(pos)
        for li, blk in enumerate(self.blocks):
            q, k, v = blk.qkv(x)
            if kv_writer is not None:
                kv_writer(li, k, v)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = blk.finish_attn(x, attn)
        return self.ln_f(x) @ self.wte.weight.T

    # ------------------------------------------------------------------ #
    # paged decode step: one new token per sequence, K/V gathered through
    # block tables (this is the heart of PagedAttention, minus the fused CUDA)
    # ------------------------------------------------------------------ #
    def decode_step_paged(self, ids: torch.Tensor, positions: torch.Tensor,
                          paged_kv) -> torch.Tensor:
        """ids [S, 1], positions [S] -> logits [S, vocab] for S sequences.

        paged_kv: a PagedKV (paging.py) holding K/V pools + block tables.
        """
        S = ids.shape[0]
        x = self.wte(ids) + self.wpe(positions).unsqueeze(1)   # [S, 1, d]
        for li, blk in enumerate(self.blocks):
            q, k_new, v_new = blk.qkv(x)                        # [S, H, 1, hd]
            paged_kv.append_token(li, k_new, v_new)
            k, v, mask = paged_kv.gather(li)                    # padded [S, H, L, hd]
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = blk.finish_attn(x, attn)
        return (self.ln_f(x) @ self.wte.weight.T)[:, 0, :]

    # ------------------------------------------------------------------ #
    @classmethod
    def from_hf(cls, name: str = "gpt2", device="cuda",
                dtype=torch.float16) -> "MinimalGPT2":
        from transformers import GPT2LMHeadModel

        hf = GPT2LMHeadModel.from_pretrained(name)
        cfg = hf.config
        m = cls(vocab=cfg.vocab_size, ctx=cfg.n_positions, d=cfg.n_embd,
                n_layers=cfg.n_layer, n_heads=cfg.n_head)
        sd = hf.state_dict()

        def cp(dst, src, transpose=False):
            with torch.no_grad():
                dst.copy_(src.T if transpose else src)

        cp(m.wte.weight, sd["transformer.wte.weight"])
        cp(m.wpe.weight, sd["transformer.wpe.weight"])
        for i, blk in enumerate(m.blocks):
            p = f"transformer.h.{i}."
            cp(blk.ln_1.weight, sd[p + "ln_1.weight"]); cp(blk.ln_1.bias, sd[p + "ln_1.bias"])
            # HF GPT-2 uses Conv1D: weight is [in, out] -> transpose for Linear
            cp(blk.attn_qkv.weight, sd[p + "attn.c_attn.weight"], transpose=True)
            cp(blk.attn_qkv.bias, sd[p + "attn.c_attn.bias"])
            cp(blk.attn_proj.weight, sd[p + "attn.c_proj.weight"], transpose=True)
            cp(blk.attn_proj.bias, sd[p + "attn.c_proj.bias"])
            cp(blk.ln_2.weight, sd[p + "ln_2.weight"]); cp(blk.ln_2.bias, sd[p + "ln_2.bias"])
            cp(blk.mlp_fc.weight, sd[p + "mlp.c_fc.weight"], transpose=True)
            cp(blk.mlp_fc.bias, sd[p + "mlp.c_fc.bias"])
            cp(blk.mlp_proj.weight, sd[p + "mlp.c_proj.weight"], transpose=True)
            cp(blk.mlp_proj.bias, sd[p + "mlp.c_proj.bias"])
        cp(m.ln_f.weight, sd["transformer.ln_f.weight"])
        cp(m.ln_f.bias, sd["transformer.ln_f.bias"])
        return m.to(device=device, dtype=dtype).eval()
