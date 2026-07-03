# Predict before you run — Module 7

The toy engine serves 32 mixed-length requests (16-128 new tokens each)
through identical kernels; only the ADMISSION POLICY varies.

## P1. Why batching pays at all

Decode reads all weights once per step regardless of batch size (the KV
cache is per-sequence, weights are shared).

- Batch 1: 0.25 GB read → 1 token. Batch 8: 0.25 GB (+8 small KV reads) →
  8 tokens. Per-token weight traffic drops by ______×.
- So does batch-8 total throughput = 8× batch-1? What per-sequence costs
  still scale linearly?

## P2. Static vs continuous

Static batches of 8 with generation lengths ranging 16-128: the batch runs
until its LONGEST member finishes.

- Average utilization of a static batch's slots ≈ mean(len)/max(len) for
  our mix ≈ ______ %
- Continuous batching refills a slot the step it frees. Predict the
  throughput gap static → continuous: ______ %
- Now predict the TTFT p50 gap (hint: in static mode, when does request #9
  START? In continuous mode?). This is the metric continuous batching
  actually revolutionized.

## P3. The vLLM gap

Your toy engine gathers KV blocks with a Python loop per layer per step;
vLLM does it inside one fused CUDA kernel, under CUDA graphs, in C++.

- toy-continuous measured ______ total tok/s (run bench_toy.py)
- Prediction for vllm-gpt2 on the same workload: ______ tok/s
- Which fraction of the gap is kernels vs scheduler language? How would you
  even attribute it? (Sketch the experiment — then run Module 3a's profiler
  on the toy engine and check.)

## After running

Three numbers to narrate: throughput static→continuous (modest), TTFT p50
static→continuous (huge), toy→vLLM (humbling). All three sentences are
"the same kernels, different ______."
