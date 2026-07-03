# Module 3a — Profiling: Look at the Time, Don't Guess

**Goal:** acquire the daily tool of the trade. Modules 1-3 told you *stories*
about where time goes (recompute! overhead! launches!). A profiler shows you
the truth in one screen — and every claim this curriculum has made so far is
verifiable in a trace you're about to record.

---

## Concept

`torch.profiler` records every op and CUDA kernel with timestamps into a
Chrome trace. Open it in [Perfetto](https://ui.perfetto.dev) (or
`chrome://tracing`) and you see two rows that matter:

```
CPU  ████ python/dispatch ████ launch ██ launch ██ launch ...
GPU      ▂▂ kern ▂▂  gap  ▂ kern ▂  gap  ▂ kern ▂   <- gaps = GPU starving
```

The **gaps in the GPU row** are the entire Module 3 story. Eager decode of a
small model: hundreds of tiny kernels per token, each preceded by a ~10 µs
launch (you measured 11.6 µs on this machine in Module 0), GPU idle between
them. After CUDA graphs: one launch, one dense block of kernels, no gaps.

## Run it

```bash
uv run python 03a-profiling/profile_decode.py          # writes results/traces/*.json
# then open https://ui.perfetto.dev and load each trace
```

The script profiles three decode variants (naive, kv-cache, compiled) for a
few tokens each and prints each variant's top ops by CUDA time.

## Find it in the trace (do these, write the numbers down)

1. **Count kernels for one decode step** in `kv_cache_eager.json` (zoom until
   one step spans your screen; the repeating pattern is one transformer layer
   ×12). Now count them in `compiled_cudagraphs.json`. Ratio?
2. **Measure a gap** between two consecutive GPU kernels in the eager trace.
   Compare it to Module 0's measured launch overhead. Coincidence?
3. In the **naive** trace, find the attention matmul whose duration GROWS
   step by step (the O(n²) re-forward, visible as a widening staircase).
4. Find the `cudaMemcpyAsync` D2H at each step's end — that's `argmax`
   syncing the sampled token back to Python. What would batching do to its
   relative cost?
5. In the compiled trace, locate the CUDA-graph replay (one fat
   `cudaGraphLaunch` instead of the kernel confetti). Measure a full step in
   both traces; do the ratios match your measured 140 → 728 tok/s?

## Reading list

- [torch.profiler docs](https://pytorch.org/docs/stable/profiler.html) — the 20 lines you'll reuse forever.
- [Perfetto UI](https://ui.perfetto.dev) — W/A/S/D navigation; `m` measures a selection.
- Nsight Systems (`nsys profile python ...`) — same idea, deeper CUDA detail (worth one session; the mental model transfers 1:1).
- Horace He, [*Brrrr*](https://horace.io/brrr_intro.html) — now re-read it *with* your traces open.

## Explain-it-back

1. Your GPU row shows kernels back-to-back with no gaps, but throughput is
   still far below the roofline ceiling. What regime are you in now, and
   what's the next lever?
2. Why does `torch.cuda.synchronize()` before/after the timed region matter
   for *wall-clock* timing but corrupt *per-op* understanding if sprinkled
   inside the loop?
3. A teammate says "the model is slow because of attention". Describe the
   30-second trace check that confirms or kills the claim.

## Next → `04-flash-attention/`
