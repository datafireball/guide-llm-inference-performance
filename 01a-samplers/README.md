# Module 1a — Samplers From Scratch

**Goal:** own the last centimeter of the pipeline — logits → token. Every
token any engine emits passes through one of these five transforms, they're
on the per-token hot path, and they're the piece most engineers have never
actually written.

---

## Concept

The model hands you `logits[vocab]` — unnormalized scores. Decoding policy is
what you do next:

| Sampler | Transform | Knob means |
|---|---|---|
| **greedy** | `argmax` | determinism (and what spec-decode verifies against) |
| **temperature** | `logits / T` before softmax | T<1 sharpens, T>1 flattens; T→0 = greedy |
| **top-k** | keep k best, renormalize | fixed-size candidate set |
| **top-p** (nucleus) | keep smallest set with cumulative prob ≥ p | adaptive set: narrow when confident, wide when not |
| **min-p** | keep tokens with prob ≥ p · max_prob | scales the cutoff by the model's own confidence |

Composition order matters and is a real interview question: HF applies
temperature → top-k → top-p. Applying top-k *after* renormalizing top-p gives
different tokens than the reverse.

## Why this is a *performance* module

1. **It's on the hot path.** Module 3 got decode to ~1.4 ms/token. A naive
   top-p does a full 50k-vocab **sort** every token — run `bench.py` and see
   what fraction of your token budget the sampler eats.
2. **It gates speculative decoding.** Module 8's acceptance rule compares
   draft proposals against the target's *sampling* distribution; greedy
   verification is the special case you'll implement first.
3. **Batched sampling** (Module 7) means every request in the batch can carry
   different T/k/p — engines fuse this into one kernel.

## Run it

```bash
uv run pytest 01a-samplers/test_exercise.py -q   # implement exercise_samplers.py first
uv run python 01a-samplers/bench.py              # sampler cost in µs/token
```

## Original sources

- Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) (2019) — nucleus (top-p) sampling.
- Fan et al., [*Hierarchical Neural Story Generation*](https://arxiv.org/abs/1805.04833) (2018) — top-k.
- [min-p sampling](https://arxiv.org/abs/2407.01082) (2024) — the modern default in many local-inference stacks.
- HF `LogitsProcessor` [source](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py) — the production reference your tests compare against.

## Explain-it-back

1. Why is temperature applied to *logits* rather than to probabilities?
2. Top-p with p=0.9: the model is 95% confident in one token. How many tokens
   survive? Same p, flat distribution over 1000 tokens — now how many?
3. Why does min-p handle the "confident model" and "uncertain model" cases
   more gracefully than top-k?
4. Your top-p sorts 50,257 logits every token. Sketch two ways production
   kernels avoid paying a full sort.
5. Greedy spec-decode verification (Module 8) needs bit-identical argmax
   between two runs of the same model. Name two things that can break that.

## Next → `02-kv-cache/`
