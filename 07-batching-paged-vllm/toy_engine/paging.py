"""Paged KV storage: the OS-virtual-memory trick applied to the KV cache.

The problem it solves (Kwon et al., SOSP 2023): a contiguous cache must
reserve max_seq_len for EVERY request up front. Real requests vary wildly in
length, so most of that reservation is dead — the vLLM paper measured 60-80%
of KV memory wasted in prior systems. Chop the cache into fixed-size BLOCKS,
hand them out on demand, and waste drops to <4% (only the last partial block
of each request). Same trade as OS paging: one level of indirection (the
block table) buys near-zero fragmentation.

Bookkeeping contract (kept deliberately explicit for teaching):
    lengths[slot]  == tokens whose K/V are durably stored
    one decode step = ensure_capacity() -> per-layer append_token()+gather()
                      -> advance()
    append_token never advances lengths; only advance() does, once per step.
"""
from __future__ import annotations

import torch


class BlockAllocator:
    """Fixed pool of block ids with a free list — an OS page allocator with
    no eviction (preemption/swapping is discussed in the Module 7 README)."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.free: list[int] = list(range(num_blocks))

    def alloc(self) -> int:
        if not self.free:
            raise MemoryError("out of KV blocks")
        return self.free.pop()

    def free_blocks(self, blocks: list[int]) -> None:
        self.free.extend(blocks)

    @property
    def n_free(self) -> int:
        return len(self.free)


class PagedKV:
    """K/V pools [layers, num_blocks, heads, block_size, head_dim] plus one
    block table per active sequence. A sequence's cache lives wherever its
    blocks happened to land — nothing is contiguous across blocks."""

    def __init__(self, n_layers: int, n_heads: int, head_dim: int,
                 num_blocks: int, block_size: int = 16,
                 device="cuda", dtype=torch.float16):
        self.block_size = block_size
        self.n_layers, self.n_heads, self.head_dim = n_layers, n_heads, head_dim
        shape = (n_layers, num_blocks, n_heads, block_size, head_dim)
        self.k_pool = torch.zeros(shape, device=device, dtype=dtype)
        self.v_pool = torch.zeros(shape, device=device, dtype=dtype)
        self.allocator = BlockAllocator(num_blocks)
        self.block_tables: list[list[int]] = []   # slot -> block ids
        self.lengths: list[int] = []              # slot -> stored tokens

    # -------------------------------------------------------------- #
    # sequence lifecycle
    # -------------------------------------------------------------- #
    def blocks_needed(self, n_tokens: int) -> int:
        return (n_tokens + self.block_size - 1) // self.block_size

    def can_admit(self, n_tokens: int) -> bool:
        return self.allocator.n_free >= self.blocks_needed(n_tokens)

    def add_sequence(self, k_prefill: torch.Tensor,
                     v_prefill: torch.Tensor) -> int:
        """Admit a sequence. k/v_prefill: [layers, heads, T, head_dim] from
        the prefill forward. Returns the sequence's batch slot."""
        T = k_prefill.shape[2]
        table = [self.allocator.alloc() for _ in range(self.blocks_needed(T))]
        for i, b in enumerate(table):
            s, e = i * self.block_size, min((i + 1) * self.block_size, T)
            # pool[:, b, :, :e-s] is [layers, heads, e-s, hd] — matches slice
            self.k_pool[:, b, :, : e - s] = k_prefill[:, :, s:e]
            self.v_pool[:, b, :, : e - s] = v_prefill[:, :, s:e]
        self.block_tables.append(table)
        self.lengths.append(T)
        return len(self.block_tables) - 1

    def remove_sequence(self, slot: int) -> None:
        """Free the sequence's blocks — instantly reusable by the next admit.
        (This immediate reuse is what static batching can't do.)"""
        self.allocator.free_blocks(self.block_tables[slot])
        del self.block_tables[slot]
        del self.lengths[slot]

    # -------------------------------------------------------------- #
    # one decode step
    # -------------------------------------------------------------- #
    def ensure_capacity(self) -> None:
        """Before a step: any sequence whose next token would spill past its
        last block gets one more block."""
        for slot, table in enumerate(self.block_tables):
            if self.lengths[slot] == len(table) * self.block_size:
                table.append(self.allocator.alloc())

    def append_token(self, layer: int, k_new: torch.Tensor,
                     v_new: torch.Tensor) -> None:
        """Write this step's K/V ([S, heads, 1, head_dim]) at position
        lengths[slot]. Python loop for clarity — vLLM fuses this write into
        the attention kernel itself."""
        for slot in range(len(self.lengths)):
            pos = self.lengths[slot]
            b = self.block_tables[slot][pos // self.block_size]
            off = pos % self.block_size
            self.k_pool[layer, b, :, off] = k_new[slot, :, 0]
            self.v_pool[layer, b, :, off] = v_new[slot, :, 0]

    def gather(self, layer: int):
        """Padded (k, v, mask) over each sequence's blocks INCLUDING the token
        just appended this step: k/v [S, heads, L, head_dim], additive mask
        [S, 1, 1, L]. The block-table indexing below is the 'paged' in paged
        attention."""
        S = len(self.lengths)
        cur = [ln + 1 for ln in self.lengths]      # +1 = this step's token
        L = max(cur)
        k = torch.zeros(S, self.n_heads, L, self.head_dim,
                        device=self.k_pool.device, dtype=self.k_pool.dtype)
        v = torch.zeros_like(k)
        mask = torch.full((S, 1, 1, L), float("-inf"),
                          device=k.device, dtype=k.dtype)
        for slot in range(S):
            n_blocks = self.blocks_needed(cur[slot])
            table = self.block_tables[slot][:n_blocks]
            span = min(n_blocks * self.block_size, L)
            got_k = self.k_pool[layer, table]      # [n_blocks, heads, bs, hd]
            got_v = self.v_pool[layer, table]
            k[slot, :, :span] = got_k.permute(1, 0, 2, 3).reshape(
                self.n_heads, -1, self.head_dim)[:, :span]
            v[slot, :, :span] = got_v.permute(1, 0, 2, 3).reshape(
                self.n_heads, -1, self.head_dim)[:, :span]
            mask[slot, :, :, : cur[slot]] = 0.0
        return k, v, mask

    def advance(self) -> None:
        """After ALL layers ran for this step: the appended token is durable."""
        for slot in range(len(self.lengths)):
            self.lengths[slot] += 1

    @property
    def n_free_blocks(self) -> int:
        return self.allocator.n_free
