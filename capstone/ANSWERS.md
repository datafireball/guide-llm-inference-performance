# Capstone — Answer Key

This is the reference version of the perf report's five questions, using the
numbers this repo actually measured (`results/progression.csv`,
`results/machine.json`), plus the oral-exam table.

## 1. The ladder

| rung | tok/s | what it bought | mechanism |
|---|---|---|---|
| CPU naive | 9.2 | the honest floor | re-forwards all n tokens every step: ~113× redundant compute (22,500 vs 200 token-forwards for our workload), compute-bound on 0.73 TFLOP/s |
| CPU + KV cache | 34.9 | 3.8× | caches immutable K/V; each step forwards 1 token; lands at 71% of the CPU's 49 tok/s weight-streaming ceiling — now bandwidth-bound |
| 3090 eager KV | 140 | 4× | hardware: 834 GB/s and parallel matmuls. But TPOT 7.1 ms vs a 0.3 ms bandwidth floor = overhead-bound: ~600 kernel launches × 11.56 µs per token |
| + torch.compile | 251 | 1.8× | Inductor fuses many small ops into few kernels and removes Python dispatch from the loop — fewer launches, intermediates stay in registers |
| + CUDA graphs | 728 | 2.9× (5.2× vs eager) | the whole step becomes ONE `cudaGraphLaunch` replay on frozen addresses (this is why the static KV cache exercise exists); ITL p99 drops 8.4 → 2.0 ms |
| toy engine, sequential → continuous-16 | 102 → 219 total | 2.1× | one weight-read serves up to 16 sequences (arithmetic intensity ∝ B); iteration-level admission cuts TTFT p50 10,146 → 1,076 ms |
| vLLM, same workload | 10,468 | 48× over toy | the same scheduling ideas executed in fused paged-attention kernels under CUDA graphs with a C++ scheduler, at memory-max batch |
| speculative (gpt2-large) | 47.8 → 71.0 | 1.48× | draft proposes 4, target verifies in one weight-read; mean 3.2 accepted/pass; bit-identical output |

## 2. The gap (nano-vllm vs vLLM)

219 vs 10,468 total tok/s = **~48×** on identical hardware and workload.
Attribution, largest first: (a) **the per-step Python KV gather** — the toy
engine loops over layers × blocks in Python each decode step, exactly the
overhead-bound regime Module 3 measured (launch/dispatch floor of
milliseconds vs vLLM's fused paged-attention kernel doing the gather inside
one kernel); (b) **no CUDA graphs** — Module 3 showed 5.2× on this GPU for
removing launch overhead from an eager step; (c) **scheduler in Python vs
C++** and (d) **smaller effective batch** — paged allocation lets vLLM pack
far more sequences into the same VRAM. Attack (a) first — a fused
paged-decode kernel — because it is prerequisite to (b): you cannot graph a
step that round-trips through Python. Expected gain: the toy step is
~16/219 s ≈ 73 ms; a kernelized+graphed step for batch-16 gpt2 should run in
low single-digit ms → order-of-magnitude, closing most of the gap.

## 3. The roofline

gpt2 fp16 weights ≈ 0.25 GB → weight-stream floor = 0.25/834 ≈ **300 µs/token**
→ batch-1 ceiling ≈ **3,340 tok/s** on the 3090; CPU fp32 ceiling ≈ 24.5/0.50
≈ **49 tok/s**.

| config | measured | % of its ceiling | regime |
|---|---|---|---|
| CPU naive | 9.2 | 19% | compute-bound (redundant re-forward) |
| CPU KV | 34.9 | **71%** | bandwidth-bound — the healthiest number on the board |
| 3090 eager KV | 140 | 4.2% | overhead-bound (launches) |
| + compile | 251 | 7.5% | overhead-bound, less so |
| + CUDA graphs | 728 | 22% | still overhead-bound: 1.37 ms/step vs 0.30 ms floor; remaining cost is per-token sync/argmax/Python between replays |
| vLLM b≈32 | 10,468 total | ~10% of 32×ceiling | scheduler+kernel bound; far from both walls (a 124M model is simply too small to saturate a 3090) |

Nothing on the GPU side ever touches the bandwidth wall — the recurring
lesson: for small models the enemy is overhead, not physics.

## 4. Capacity (KV formula: 2·L·H_kv·d·ctx·bytes)

gpt2 fp16: 2·12·12·64·2 = **36 KiB/token** → a 512-token session = **18 MiB**.
On 24 GB minus 0.25 GB weights: ~23.7 GB / 18 MiB ≈ **~1,300 sessions** — KV
is never gpt2's constraint; batch is capped by compute/scheduling instead.
Llama-3-8B fp16 (GQA-8): 2·32·8·128·2 = **128 KiB/token** → 512-token session
= **64 MiB**. 24 GB − 16 GB weights = 8 GB → **~125 concurrent sessions**.
The same model with MHA (32 KV heads) would need 256 MiB/session → **~31
sessions**. GQA is therefore worth **4× the users per GPU** at identical
weights and workload — Module 6's bytes argument denominated in revenue.

## 5. Next 10× (one month, this GPU), ranked

1. **Triton paged-decode kernel** — the measured 48× toy→vLLM gap is mostly
   the Python per-layer gather; this is the biggest single lever and a
   prerequisite for #2. (Modules 4a + 7 built exactly the skills.)
2. **CUDA-graph the decode step** — Module 3 measured 5.2× from launch
   removal on this GPU; only possible once #1 makes the step Python-free.
   Together, #1+#2 are most of the 48×.
3. **Prefix caching** — free TTFT/prefill wins whenever prompts share
   prefixes; zero quality risk, modest engineering (hash block table).
   Workload-dependent, so it ranks below the unconditional kernel wins.
4. **Speculative decoding** — measured 1.48× (with 3.2/4 acceptance) and it's
   a *latency* win at low load only; it does not raise a saturated server's
   throughput ceiling (Module 8, Q5).
5. **int8 W8A8** — last, with data: Module 5 measured bnb int8 at 0.24× fp16
   on this class of model; gpt2 is overhead-bound, so byte savings buy
   nothing until #1/#2 land, and even then a 124M model's 0.25 GB of weights
   was never the bottleneck.

## Oral exam — one line each (mechanism · cost · number on this hardware)

1. **KV cache** — cache immutable K/V, forward only the new token · O(ctx) memory per sequence · 9.2→34.9 CPU.
2. **Static cache + compile** — fused kernels, no Python in loop · compile latency, static shapes · 140→251.
3. **CUDA graphs** — replay frozen kernel sequence, one launch/step · frozen shapes+addresses · 251→728.
4. **FlashAttention** — tile + online softmax, no [n,n] in HBM · none (exact) · 147→4.6 ms, 19.2 GB→266 MB at n=4096.
5. **Triton kernels** — fuse ops, touch HBM once · dev effort · softmax fused ~4× vs eager; FA kernel runs 16k ctx that MATH OOMs.
6. **Quantization** — fewer bits/weight → fewer bytes/token · accuracy risk + dequant work · int8 0.24× (the trap), nf4 0.64×, memory 1509→566 MB.
7. **GQA/MQA** — share K/V heads → cache ÷ group · quality (needs pretraining) · 6.9× attention step at 16k ctx; 4× users for Llama-8B.
8. **Continuous batching** — refill slots per step · scheduler complexity · TTFT p50 10,146→1,076 ms; 102→219 tok/s.
9. **PagedAttention** — KV as paged virtual memory · block-table indirection · <4% fragmentation; enables vLLM's 10,468.
10. **Speculative decoding** — draft k, verify in one pass · draft compute, exactness bookkeeping · 47.8→71.0 (1.48×, 3.2 accepted).
