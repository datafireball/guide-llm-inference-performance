# Module 7 — Answer Key

Measured (32 mixed-length requests, gpt2, 3090):

| config | total tok/s | TTFT p50 | TTFT p99 |
|---|---|---|---|
| toy sequential | 101.8 | 10,146 ms | 21,015 ms |
| toy static-8 | 195.2 | 5,250 ms | 8,581 ms |
| toy continuous-8 | 204.8 | 3,399 ms | 8,685 ms |
| toy continuous-16 | 218.8 | **1,076 ms** | 6,504 ms |
| **vLLM** (gpt2) | **10,468** | — | — |
| vLLM (Qwen2.5-1.5B) | 2,922 | — | — |

## Explain-it-back

**1. Why does batching raise throughput but not single-stream latency?**
A decode step reads all weights once regardless of B; B sequences riding the
same read means arithmetic intensity rises from ~2 to ~2B FLOP/byte — the GPU
finally computes instead of waiting on HBM. Fleet throughput scales ~B until
you approach the compute roofline or run out of KV memory. But each sequence
still requires one forward pass per its own token, serially; its ITL is the
same step time (marginally worse at large B when the step goes
compute-bound). Batching amortizes the weight-read; it cannot make any single
autoregressive chain shorter.

**2. What does static batching waste, and at what granularity does
continuous batching act?**
Two wastes: (a) *tail idling* — a static batch runs until its longest member
finishes, so a slot whose 16-token request finished idles while the
128-token member grinds on (mean utilization ≈ mean_len/max_len); (b) *queue
latency* — arriving requests wait for the entire current batch to drain.
Continuous (Orca, "iteration-level") batching reschedules at **every decode
step**: a slot frees the moment its sequence emits EOS and is refilled with a
queued request next step. Our numbers show where the win lands: throughput
195 → 205 (+5%, modest) but TTFT p50 5,250 → 3,399 → **1,076 ms** at batch 16
— an ~5× latency win. Continuous batching is primarily a *TTFT/fairness*
revolution, secondarily a throughput one.

**3. The PagedAttention ↔ virtual memory analogy.**
KV cache = a process's address space; a **page** = a fixed-size block of KV
slots (e.g. 16 tokens × all layers/heads); the per-sequence **block table** =
page table mapping logical position → physical block; allocation is
on-demand (a new page only when the previous fills). This kills the
fragmentation of contiguous max-length pre-allocation (reserving 2048 slots
for a request that emits 30 tokens wastes ~98%; vLLM reports 60–80% waste →
<4%). **Copy-on-write** = multiple sequences' block tables pointing at the
same physical page (shared system prompt, beam-search siblings, best-of-N),
copied only when one branch writes into it — shared prefixes become nearly
free, and more sequences fit → bigger effective batch.

**4. What caps batch size, and how do Modules 5–6 raise the cap?**
KV-cache memory, mostly (then compute saturation and TTFT SLOs). Each
sequence carries `2·L·H_kv·d·ctx·bytes` of cache; VRAM minus weights divided
by that is your max B. Module 5 shrinks the *weights* term (fp16→int4 frees
~10 GB on a 7B), Module 6 shrinks the *per-sequence* term (GQA-8 = 4× more
sequences); quantized KV (int8/fp8) doubles it again. Every byte saved
anywhere becomes batch, and batch becomes throughput.

**5. How do batch size and an SLO set the operating point?**
Throughput rises ~monotonically with B while p99 TTFT/ITL degrade (deeper
admission queues, longer compute-bound steps). The dial: pick the largest B
(or token budget per step) whose p99 still meets the SLO — chat products cap
B lower (ITL-sensitive), offline batch jobs run at memory-max B. Our own
table is the dial in action: batch 16 quadrupled TTFT-p50 *improvement* while
adding 7% throughput over batch 8.

## PREDICT.md — worked arithmetic

**P1.** Per-token weight traffic drops **8×** at batch 8 (0.25 GB read → 8
tokens). But measured toy throughput went 101.8 → 195.2 = **1.9×**, not 8×:
the toy engine's per-sequence costs — Python KV-block gathers per layer per
step, per-request sampling and bookkeeping — scale linearly with B and
dominate long before the weight-read amortization runs out. (vLLM's 10,468 on
identical hardware shows the 8× was really there, buried under Python.)

**P2.** Slot utilization of a static batch ≈ mean(len)/max(len) ≈ 72/128 ≈
**56%** for a 16–128 mix. Predicted static → continuous throughput gap:
recover part of that ~44% idle → tens of percent at best; measured **+5%**
(195→205) because the toy scheduler's overhead eats most of it. TTFT is the
real story: static request #9 starts only when the *first whole batch*
retires (minutes of queue at the tail — p50 5,250 ms); continuous admits it
the first step a slot frees (p50 3,399 ms, and 1,076 ms with 16 slots).

**P3.** Toy-continuous-16: **218.8 tok/s**. vLLM on the same workload:
**10,468 tok/s** — a **48×** gap. Attribution: fused paged-attention CUDA
kernels vs a Python loop over KV blocks per layer per step; CUDA-graphed
decode steps vs eager launches (Module 3 measured that alone worth ~5×); C++
scheduler vs Python; plus bigger effective batches from paged memory. To
attribute honestly: profile the toy engine (Module 3a) and read what fraction
of a step is the Python gather vs kernels — then replace one variable at a
time (e.g. swap in a fused gather kernel, keep the Python scheduler). The
three sentences: same kernels, different **admission policy** (sequential →
static); same kernels, different **scheduling granularity** (static →
continuous); same *scheduling idea*, different **kernels/runtime**
(toy → vLLM).
