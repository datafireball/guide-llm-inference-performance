# LLM Inference Performance — A Hands-On Curriculum

> Become an expert in **LLM inference** (not training), from first principles
> up. Start with a naive language model on CPU, layer on one technique at a
> time, and **watch tokens/sec climb** — every number below was measured on
> the hardware this repo lives on (RTX 3090 + WSL2), not quoted from a paper.

The method is the point. Every module runs the same loop:

> **PREDICT** (roofline arithmetic, before touching the GPU) →
> **IMPLEMENT** (skeleton + correctness tests you must pass) →
> **MEASURE** (the shared harness, logged to one CSV) →
> **EXPLAIN** (Explain-it-back questions; answer keys on the `solutions` branch)

That loop — numbers before experiments, implementations before opinions — is
the working style of the strongest inference engineers, and it's what this
curriculum trains.

---

## The measured ladder (this machine, `results/progression.csv`)

| Rung | Config | tok/s | The lesson |
|---|---|---:|---|
| 1 | gpt2, naive full recompute, CPU | **9.2** | the floor: O(n²) redundant work |
| 2 | + KV cache, CPU | **34.9** | stop redoing work → 3.8× |
| 3 | same two on the 3090 | 133 → **139** | tiny model on fast GPU: cache barely helps — you're *overhead-bound* |
| 4 | + torch.compile (StaticCache, fullgraph) | **251** | fuse kernels, evict Python |
| 5 | + CUDA graphs (`reduce-overhead`) | **728** | one launch/token; ITL p99 8.4→2.0 ms |
| 6 | FlashAttention kernel @ 4096 ctx | 147 ms → **4.6 ms** | O(n²)→O(n) HBM traffic; MATH OOMs @ 8192, FLASH doesn't |
| 7 | toy paged-KV engine, 32 mixed requests | 102 → **219** total tok/s | continuous batching; TTFT p50 10.1 s → **1.1 s** |
| 8 | **vLLM**, identical workload | **10,468** total tok/s | fused paged kernels + real scheduler: 48× the toy |
| — | speculative (gpt2-large + distilgpt2 draft) | 47.8 → **71.0** | 1.49× with output *bit-identical* to the target |
| — | quantization (gpt2-large int8/nf4 @ batch 1) | 46.6 → 11.3 / 29.9 | memory 1509→566 MB but **slower** — the honest lesson |

Chart: `results/progression_throughput_tok_s.png` · machine constants:
`results/machine.json` (measured: 834 GB/s, 67.4 fp16 TFLOPs, 11.6 µs/launch).

---

## Curriculum map

| # | Module | You implement | Measured on this repo |
|---|---|---|---|
| 0 | [`00-foundations`](00-foundations/) | — (measure YOUR roofline: `bench.py`) | 834 GB/s, 11.6 µs launch |
| 1 | [`01-naive-baseline`](01-naive-baseline/) | the naive greedy loop | 9.2 tok/s CPU |
| 1a | [`01a-samplers`](01a-samplers/) | greedy/temp/top-k/top-p/min-p vs HF warpers | sampler µs/token |
| 2 | [`02-kv-cache`](02-kv-cache/) | KV-cached decode (must match naive exactly) | 34.9 CPU / 139 GPU |
| 3 | [`03-compile-cudagraphs`](03-compile-cudagraphs/) | a static KV cache (address-stability tested) | 728 tok/s |
| 3a | [`03a-profiling`](03a-profiling/) | — (record + read Chrome traces) | `results/traces/` |
| 4 | [`04-flash-attention`](04-flash-attention/) | (see 4a) | 32× kernel, OOM→fine |
| 4a | [`04a-triton`](04a-triton/) | fused softmax + **FlashAttention tile loop** | ≈ SDPA-flash @ 4k |
| 5 | [`05-quantization`](05-quantization/) | int8 absmax quant + error analysis | mem ↓2.7×, speed ↓ (!) |
| 6 | [`06-attention-variants`](06-attention-variants/) | GQA attention (zero-copy, memory-gated test) | MQA 6.9× @ 16k ctx |
| 7 | [`07-batching-paged-vllm`](07-batching-paged-vllm/) | read/extend **toy_engine/** (paged KV + continuous batching, ~400 lines, verified vs HF) | 219 toy / 10,468 vLLM |
| 8 | [`08-speculative-decoding`](08-speculative-decoding/) | the acceptance rule + full spec loop (exactness-tested) | 1.49×, 3.2 acc/pass |
| 9 | [`09-serving-distributed`](09-serving-distributed/) | — (Modal template: TP/PP, ready to launch) | prose + `modal_run.py` |
| 10 | [`10-reasoning-inference`](10-reasoning-inference/) | best-of-N cost curve | quality↔latency knob |
| ★ | [`capstone`](capstone/) | **nano-vllm**: your engine behind streaming HTTP + perf report | **PASS: 212.6 tok/s, TTFT p99 884 ms** |

Each module dir: `README.md` (concept + sources + Explain-it-back) ·
`PREDICT.md` (do this first) · `exercise_*.py` + `test_exercise.py` (the
gate) · `bench.py` (the measurement) · a notebook with executed outputs and
interactive visualizations (`viz/`, 16 components).

**Solutions**: `git switch solutions` — reference implementations for every
exercise (all tests green) plus `ANSWERS.md` per module with worked
arithmetic for every PREDICT blank and every Explain-it-back question.
Stay on `master` until you've genuinely attempted each one.

## How to use this repo

```bash
git clone https://github.com/datafireball/guide-llm-inference-performance.git
cd guide-llm-inference-performance
uv venv && uv pip install -e .            # torch CUDA, transformers, pytest, ...
uv run python 00-foundations/bench.py     # measure YOUR machine's constants first

# then per module, in order:
cat 01-naive-baseline/PREDICT.md          # 1. predict (write numbers down)
$EDITOR 01-naive-baseline/exercise_naive.py
uv run pytest 01-naive-baseline/ -q       # 2. implement until green
uv run python 01-naive-baseline/bench.py  # 3. measure, reconcile with step 1
# 4. answer Explain-it-back; check ANSWERS.md on `solutions`

uv run python -m bench.plot               # the ladder, from YOUR rows
```

vLLM lives in its own env (it pins torch): `uv venv .venv-vllm && uv pip
install --python .venv-vllm/bin/python vllm`, then
`.venv-vllm/bin/python 07-batching-paged-vllm/bench_vllm.py`.

## Metrics (defined once in `bench/harness.py`, used everywhere)

| Metric | Meaning | Bound by |
|---|---|---|
| **throughput** (tok/s) | decode tokens / decode second | memory bandwidth |
| **TTFT** | time to first token | prefill (compute) |
| **TPOT** | mean time per output token | decode (bandwidth) |
| **ITL p50/p90/p99** | inter-token latency percentiles — **SLOs are written against p99** | tail behavior |
| **total tok/s** | all tokens / wall time — what batching moves | scheduler |
| **peak mem** | GPU ceiling | weights + KV |

**The one mental model:** decode is memory-bandwidth bound (weights stream
from HBM per token); prefill is compute bound; small models on fast GPUs are
*overhead* bound. Nearly every technique here is one of three answers: move
fewer bytes, launch less often, or share the streamed bytes across more
tokens (batching).

## Anchor resources

- Raschka, *Build a Large Language Model (From Scratch)* + [`rasbt/LLMs-from-scratch`](https://github.com/rasbt/LLMs-from-scratch); *Build a Reasoning Model (From Scratch)*; the [KV-cache blog post](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms).
- Pope et al., [*Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102) — the roofline mental model.
- Kwon et al., [*PagedAttention/vLLM*](https://arxiv.org/abs/2309.06180) (SOSP '23) · Yu et al., [*Orca*](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI '22).
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) / [FA2](https://arxiv.org/abs/2307.08691) — after Module 4a you can read these as peer review.
- [gpt-fast](https://github.com/pytorch-labs/gpt-fast) · Horace He, [*Brrrr*](https://horace.io/brrr_intro.html).
- Per-module READMEs pin the rest.

## Hardware

- **Local RTX 3090 (24 GB)** — everything except Module 9's multi-GPU runs.
- **Modal** (`09-serving-distributed/modal_run.py`) — A100/H100 TP/PP runs,
  launch-ready, not executed by default (costs money).

## Provenance

`opus48-baseline` tag = the original scaffold (built by Claude Opus 4.8).
Everything after it — measurements, engine, exercises, new modules — is the
Claude Fable 5 build. `git log` tells the story commit by commit.

## License

[MIT](LICENSE). Measured numbers are from one specific machine (RTX 3090,
WSL2) — clone it and put your own numbers on the ladder.
