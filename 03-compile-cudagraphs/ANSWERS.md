# Module 3 — Answer Key

Measured: eager KV **140 tok/s** (TPOT 7.13 ms) → compile-default **251**
(3.98 ms) → CUDA graphs **728 tok/s** (TPOT 1.37 ms). Constants: 834 GB/s,
67.4 fp16 TFLOP/s, 11.56 µs/launch.

## Explain-it-back

**1. Compute- vs bandwidth- vs overhead-bound; which does compile target?**
Compute-bound: ALUs saturated (prefill, big batches). Bandwidth-bound: HBM
saturated streaming weights/KV (large-model decode). Overhead-bound: *neither*
is busy — the GPU waits on the CPU to interpret Python and enqueue tiny
kernels. `torch.compile` targets overhead (removes Python from the hot loop,
fuses many ops into few kernels) and secondarily bandwidth (fusion means
intermediates stay in registers instead of round-tripping HBM). CUDA graphs
target pure launch overhead: one `cudaGraphLaunch` replays the whole step.

**2. Why must shapes be static for CUDA graphs, and what does that imply?**
A captured graph is a frozen list of kernels with baked-in launch parameters
AND baked-in device pointers. If a tensor's shape changes, the kernel
configuration is wrong; if its address changes, the graph reads/writes freed
memory. A `torch.cat`-grown cache changes both every step. Hence the
StaticCache pattern you implemented in `exercise_static_cache.py`:
pre-allocate max_len once (address fixed forever), write in place, pass a
position index. The attention length is handled by masking, not by reshaping.

**3. Why is the first compile call slow, and what does that mean for benchmarking?**
The first call runs Dynamo tracing, Inductor codegen, C++/Triton compilation,
autotuning, and (for reduce-overhead) graph capture — seconds to minutes,
amortized over the run. Honest benchmarking therefore requires warmup
iterations that trigger compilation (and any lazy recompiles for new shapes)
*before* the timer starts; otherwise you're timing the compiler, not the
model. Our harness does warmup + 3 timed iters for exactly this reason.

**4. Why does compile help a 124M model far more than a 70B?**
The prize is roughly `overhead_per_step / total_step_time`. A 124M-model step
is ~0.3 ms of "real" memory traffic wrapped in ~7 ms of launches and Python —
compile+graphs can win 5×+ (we got 5.2×). A 70B model's step spends ~10s of ms
genuinely streaming 140 GB of weights; the same few ms of overhead it removes
are a rounding error. Compile shrinks overhead, and big models aren't
overhead-bound.

## PREDICT.md — worked arithmetic

**P1. Name the regime.**
- Compute: 2 × 124M ≈ **248 MFLOP**/step ÷ 67.4 TFLOP/s ≈ **3.7 µs**.
- Bandwidth: 0.25 GB ÷ 834 GB/s ≈ **300 µs**.
- Launches: several hundred kernels/step (~500–600 for 12 layers of eager
  GPT-2 + sampling) × 11.56 µs ≈ **5,000–7,000 µs**.
Launch overhead is 20× the bandwidth floor and 1000× the compute — decisively
**overhead-bound**. Sanity check: measured eager TPOT is 7.13 ms ≈ the launch
estimate; 7.13 ms ÷ 11.56 µs ≈ 617 launch-slots, consistent with the kernel
counts you see in Module 3a's traces.

**P2. Predictions vs measured.**
- Eager: **140 tok/s** (7.13 ms).
- +compile: **251 tok/s** (3.98 ms) — fusion cut the kernel count several-fold,
  but each remaining launch still pays.
- +CUDA graphs: **728 tok/s** (1.37 ms) — one launch per step. Remaining
  1.37 ms vs the 0.30 ms bandwidth floor: graph replay setup, the
  argmax/copy sync back to Python each token, and Python between steps.
  There's still ~4× on the table before hitting the roofline (real engines
  claw it back by keeping the whole decode loop on-device).
- More or less than Raschka's 4× on A100/0.6B? **More** (we saw 5.2×): a 124M
  model has an even smaller "real work" core, so overhead was an even larger
  fraction of the step. The smaller the model and the faster the GPU, the
  bigger the compile win.

**P3. The static-shape contract.**
`torch.cat` produces a new tensor (new address, new length) every step → the
captured graph would replay against stale pointers and wrong shapes; capture
is only valid if the cache is pre-allocated and updated in place (see
`test_address_never_changes` — `cat` cannot pass it). A fresh cache tensor per
benchmark run forces re-capture/recompile every run — you'd measure
compilation, not decode; that's why `compiled_static_generate` memoizes the
compiled step and reuses the same cache buffers.

**After running: why does compile tighten the ITL distribution, not just the mean?**
Eager p50/p99 = 7.11/8.39 ms; graphs = 1.33/1.97 ms. The eager tail is CPU
jitter — Python GC, allocator activity, OS scheduling of the launch thread —
none of which exists once the step is a single pre-baked graph replay whose
kernels were pre-allocated at capture. Removing the CPU from the loop removes
the *variance* source, not just its mean cost.
