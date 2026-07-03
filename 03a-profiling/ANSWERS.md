# Module 3a — Answer Key

Reference numbers for the "find it in the trace" items: launch overhead
measured 11.56 µs (Module 0); eager KV decode 140 tok/s (7.13 ms/step) vs
CUDA graphs 728 tok/s (1.37 ms/step). In the traces you should find:
(1) hundreds of kernels per eager step (~40–50 per layer × 12 layers +
sampling) vs a single `cudaGraphLaunch` block — a ratio of ~100:1 or more in
*launches*; (2) inter-kernel gaps of roughly 5–15 µs, i.e. the same 11.56 µs
you measured — not a coincidence, it IS the launch overhead; (3) the naive
trace's attention matmul widening step by step (the O(n²) staircase);
(4) a `cudaMemcpyAsync` D2H + sync at each step's end — argmax's token id
returning to Python; batching would leave its absolute cost flat while the
useful work per step grows B×, shrinking its relative cost; (5) step-time
ratio in the traces ≈ 7.1 : 1.4 ms, matching 140 → 728 tok/s.

## Explain-it-back

**1. GPU row is dense (no gaps) but throughput is far below the roofline —
what regime, what lever?**
You've escaped overhead-bound; the time is now *inside* kernels. Check which
wall: compute achieved-TFLOPs vs 67.4, or achieved GB/s vs 834. For batch-1
decode it will be bandwidth (each kernel is a thin matvec streaming weights).
The levers are therefore byte-levers, not launch-levers: quantize the weights
(Module 5), shrink the KV read (Module 6), or amortize the bytes across a
batch (Module 7). A dense timeline tells you overhead is done as a lever;
the roofline tells you which of the two remaining walls you're touching.

**2. Why does `torch.cuda.synchronize()` matter at the timing boundary but
corrupt understanding if sprinkled inside?**
CUDA launches are asynchronous: without a sync before reading the clock you
time the *enqueue*, not the execution, and can "measure" a 7 ms step as 200 µs.
So wall-clock timing needs a sync at start and end of the timed region. But a
sync *inside* the loop forces the CPU to drain the pipeline at that point —
the GPU can no longer overlap kernel n+1's launch with kernel n's execution,
so you serialize the very CPU/GPU concurrency you're trying to observe and
inflate per-op times. The profiler solves this properly: it timestamps on
device and needs no syncs.

**3. The 30-second check for "the model is slow because of attention."**
Record one trace of a few decode steps (`torch.profiler` with CUDA activity),
open the stats table, group by kernel name, and read attention kernels' share
of total CUDA time (in Perfetto: select one step's span, `m` to measure, and
compare the attention kernels' summed duration to the step's). If attention
is 8% of the step, the claim is dead and the real hog (usually the MLP
matmuls, or launch gaps) is sitting right there in the same table. Claims
about *where* time goes are trace queries, not debates.
