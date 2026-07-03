"""Continuous batching: never let the GPU wait for the slowest request.

Static batching runs N requests in lockstep and admits nothing until ALL N
finish — every early-finisher's slot burns as padding. Continuous batching
(Orca, OSDI 2022) re-decides membership EVERY step: a request that finishes
frees its blocks now, and a waiting request joins the very next step.

The three policies benchmarked in Module 7 are all THIS class with different
knobs — same model, same kernels, same paged KV. Throughput differences are
pure scheduling:

    sequential : max_batch=1
    static     : max_batch=N, admit_only_when_idle=True
    continuous : max_batch=N
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import torch

from .paging import PagedKV


@dataclass
class Request:
    req_id: int
    prompt_ids: torch.Tensor            # [T]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    t_arrive: float = 0.0
    t_first_token: float = 0.0
    t_done: float = 0.0

    @property
    def done(self) -> bool:
        return len(self.output_ids) >= self.max_new_tokens


class ContinuousBatcher:
    def __init__(self, model, n_kv_blocks: int = 512, block_size: int = 16,
                 max_batch: int = 8, admit_only_when_idle: bool = False,
                 device: str = "cuda"):
        self.model = model
        self.device = device
        self.max_batch = max_batch
        self.admit_only_when_idle = admit_only_when_idle
        self.paged = PagedKV(model.n_layers, model.n_heads, model.head_dim,
                             num_blocks=n_kv_blocks, block_size=block_size,
                             device=device,
                             dtype=next(model.parameters()).dtype)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []           # parallel to paged slots

    # ------------------------------------------------------------------ #
    def submit(self, req: Request) -> None:
        req.t_arrive = time.perf_counter()
        self.waiting.append(req)

    def _admit_one(self) -> None:
        """Prefill the head-of-queue request and give it a batch slot."""
        req = self.waiting.popleft()
        ids = req.prompt_ids.to(self.device)[None]          # [1, T]
        per_layer_k, per_layer_v = [], []

        def writer(layer, k, v):                            # k/v: [1, H, T, hd]
            per_layer_k.append(k[0]); per_layer_v.append(v[0])

        with torch.no_grad():
            logits = self.model(ids, kv_writer=writer)
        self.paged.add_sequence(torch.stack(per_layer_k),
                                torch.stack(per_layer_v))
        first = int(logits[0, -1].argmax())
        req.output_ids.append(first)
        req.t_first_token = time.perf_counter()
        self.running.append(req)

    def _retire_finished(self) -> None:
        # descending index so paged slots stay parallel to self.running
        for slot in range(len(self.running) - 1, -1, -1):
            if self.running[slot].done:
                self.running[slot].t_done = time.perf_counter()
                self.paged.remove_sequence(slot)
                del self.running[slot]

    # ------------------------------------------------------------------ #
    def step(self) -> None:
        """One scheduler iteration: retire -> admit -> one decode step."""
        self._retire_finished()

        can_admit = (not self.admit_only_when_idle) or not self.running
        while (self.waiting and can_admit
               and len(self.running) < self.max_batch
               and self.paged.can_admit(len(self.waiting[0].prompt_ids) + 1)):
            self._admit_one()

        if not self.running:
            return

        with torch.no_grad():
            self.paged.ensure_capacity()
            ids = torch.tensor([[r.output_ids[-1]] for r in self.running],
                               device=self.device)
            positions = torch.tensor(self.paged.lengths, device=self.device)
            logits = self.model.decode_step_paged(ids, positions, self.paged)
            self.paged.advance()
            nxt = logits.argmax(-1)
        for slot, req in enumerate(self.running):
            if not req.done:
                req.output_ids.append(int(nxt[slot]))

    def run(self, requests: list[Request]) -> dict:
        """Serve a batch of requests to completion; return serving metrics."""
        for r in requests:
            self.submit(r)
        t0 = time.perf_counter()
        while self.waiting or self.running:
            self.step()
        wall = time.perf_counter() - t0
        total_new = sum(len(r.output_ids) for r in requests)
        ttfts = sorted(r.t_first_token - r.t_arrive for r in requests)
        return {
            "wall_s": round(wall, 3),
            "total_new_tokens": total_new,
            "total_tok_s": round(total_new / wall, 1),
            "ttft_p50_ms": round(ttfts[len(ttfts) // 2] * 1000, 1),
            "ttft_p99_ms": round(ttfts[int(len(ttfts) * 0.99)] * 1000, 1),
            "n_requests": len(requests),
        }
