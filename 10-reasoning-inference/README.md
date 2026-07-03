# Module 10 — Inference-Time Scaling for Reasoning

> ▶ **Work through this module in the notebook:** [`10_reasoning_inference.ipynb`](10_reasoning_inference.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** the final shift in perspective. Everything so far made a *fixed* amount of
generation *cheaper*. This module spends *more* inference compute *deliberately* to
make the model *smarter* — the quality↔latency↔cost frontier that powers reasoning
models (o1/o3-style, DeepSeek-R1, GPT-5 Thinking). It's where inference *performance*
meets inference *capability*, and it re-frames every prior optimization as
"budget I can now spend on thinking."

---

## Concept

**Inference-time (test-time) scaling**: accuracy improves as you let the model do
more work at generation time, without retraining. The main levers:

- **Longer chains of thought** — let the model generate more reasoning tokens
  (directly multiplies decode cost — which is exactly why Modules 2–9 matter).
- **Best-of-N / self-consistency** — sample N candidate answers, pick by majority
  vote or a verifier. Trades N× compute for accuracy.
- **Verifiers / reward models / process supervision** — score candidate solutions
  (outcome or step-level) and select the best. A separate model pass per candidate.
- **Search** — beam / tree / MCTS-style search over reasoning steps.
- **Budget forcing** — cap or extend "thinking" tokens to hit a compute budget
  (the s1 paper's trick).

The economic point: reasoning models turn the **decode throughput** you spent this
whole curriculum building into *answer quality*. A 10× cheaper token (via KV cache +
quant + batching + spec-decode) is a 10× bigger thinking budget at the same cost.

## Why it matters for *performance*

- Reasoning workloads are **decode-heavy** (thousands of thinking tokens) → every
  Module 2–8 technique compounds here.
- **Prefix caching** (Module 9) is huge for best-of-N (shared prompt across samples).
- **Speculative decoding** (Module 8) is ideal for long CoT (mostly predictable text).
- The right serving config for reasoning ≠ for chat: long outputs, high decode ratio,
  batchable samples — you now know how to tune each dial.

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Raschka, *Build a Reasoning Model (From Scratch)* (Manning, 2025) + [repo](https://github.com/rasbt/reasoning-from-scratch).
- Wei et al., [*Chain-of-Thought Prompting*](https://arxiv.org/abs/2201.11903) (2022).
- Wang et al., [*Self-Consistency*](https://arxiv.org/abs/2203.11171) (2022).
- Snell et al., [*Scaling LLM Test-Time Compute Optimally...*](https://arxiv.org/abs/2408.03314) (2024).
- Muennighoff et al., [*s1: Simple test-time scaling*](https://arxiv.org/abs/2501.19393) (2025) — budget forcing.
- DeepSeek-AI, [*DeepSeek-R1*](https://arxiv.org/abs/2501.12948) (2025) — RL for reasoning at scale.

## Explain-it-back

1. Why is inference-time scaling "the reason all the earlier optimizations matter"? Express it as a budget.
2. Best-of-N vs self-consistency vs verifier-guided search — compute cost and when each wins.
3. Which prior modules compound *most* for long chain-of-thought reasoning, and why?
4. What is budget forcing, and how does it turn an open-ended "think" into a controllable cost?
5. How would you tune a vLLM deployment differently for a reasoning workload vs a chat workload?

## Next → `capstone/` — put the whole progression in one chart.
