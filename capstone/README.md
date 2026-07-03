# Capstone — Ship nano-vllm

**The bar:** an engineer at a serious inference shop can build a small serving
engine end-to-end and explain every number it produces. That's this capstone.
Not a recap — a deliverable.

---

## What you're shipping

`nano_vllm_server.py` composes everything you built into a service:

```
clients ──HTTP──▶ nano-vllm ──▶ from-scratch GPT-2      (Module 7, verified vs HF)
                    │            paged KV blocks         (Module 7)
                    │            continuous batching      (Module 7)
                    │            greedy sampling          (Module 1a)
                    └──◀ tokens stream back as they decode
```

```bash
uv run python capstone/nano_vllm_server.py     # terminal 1
curl -N -X POST localhost:8321/generate \
     -d '{"prompt": "The RTX 3090 is", "max_tokens": 40}'
uv run python capstone/load_test.py            # terminal 2 — the exam
```

## Acceptance targets (3090, gpt2, 16 concurrent clients × 64 tokens)

| Metric | Target | Why this number |
|---|---|---|
| Total throughput | ≥ 150 tok/s | ~1.5× your sequential toy-engine number — batching must pay |
| TTFT p99 | ≤ 2000 ms | continuous admission must actually work under load |
| Empty/failed streams | 0 | correctness under concurrency |

## Then: the perf report (the real deliverable)

Write `capstone/PERF_REPORT.md` answering, with numbers from YOUR runs:

1. **The ladder.** Reproduce the progression chart
   (`uv run python -m bench.plot`) and walk it: what each rung buys, and the
   mechanism behind each jump. One paragraph per rung, no hand-waving.
2. **The gap.** Your nano-vllm vs real vLLM on the identical workload
   (`results/progression.csv` has both). Attribute the gap: fused
   paged-attention kernels, CUDA graphs, scheduler overhead, Python. Which
   would you attack first, and what would you expect to gain?
3. **The roofline.** Using `results/machine.json`: what fraction of the
   bandwidth ceiling does each configuration achieve? Where does each sit on
   compute-bound / bandwidth-bound / overhead-bound?
4. **Capacity.** With the KV formula, size max concurrent 512-token sessions
   for gpt2 on 24 GB — then for Llama-3-8B, and explain what GQA (Module 6)
   buys in *users*, not just bytes.
5. **Next 10×.** You have one month and this GPU. Rank: Triton paged-decode
   kernel, CUDA-graph the decode step, int8 W8A8, speculative decoding,
   prefix caching. Defend the ranking with module numbers.

## Stretch goals (each is a real week-one-at-work task)

- Batched sampling: per-request temperature/top-p (Module 1a) inside the
  batcher, with a seeded generator per request.
- Prefix caching: hash prompt blocks; shared prefixes reuse KV blocks
  (SGLang's RadixAttention, simplified).
- Preemption: when blocks run out, evict the youngest request and re-prefill
  it later; measure TTFT-p99 impact under overload.
- Speculative decoding inside the engine: distilgpt2 drafts, gpt2 verifies
  (Module 8's loop, batched).

## The oral exam (answer without notes)

For each of the 10 techniques in the curriculum map: (a) the mechanism in one
sentence, (b) what it costs, (c) the number it moved on YOUR hardware. If you
can do that plus defend your perf report, you are conversant at the level
this curriculum promised.
