"""nano-vllm: a teaching-scale inference engine.

The three ideas that turn 100 tok/s into 1000+ tok/s of serving throughput,
each in its own file, small enough to read in one sitting:

    model.py      — GPT-2 from scratch (loads real HF weights, verified
                    logit-identical) with attention we control
    paging.py     — BlockAllocator + block tables: the KV cache as pages,
                    not one contiguous slab per request
    scheduler.py  — continuous batching: admit work the moment blocks free
                    up; never make request B wait for request A to finish

Module 7 benchmarks this engine against sequential and static-batched
serving; the capstone wraps it in a streaming HTTP server.
"""
from .model import MinimalGPT2
from .paging import BlockAllocator
from .scheduler import ContinuousBatcher, Request

__all__ = ["MinimalGPT2", "BlockAllocator", "ContinuousBatcher", "Request"]
