# Module 10 — Answer Key

## Explain-it-back

**1. Inference-time scaling as a budget.**
Test-time scaling converts tokens into accuracy: more thinking tokens, more
samples, more search = better answers at *fixed weights*. So the unit of
"smart" is the token, and the curriculum's work is a budget multiplier: this
repo took gpt2 decode from 9.2 (CPU naive) to 728 tok/s (graphs) single-
stream and to 10,468 tok/s served — call it 10× cheaper per token at the
serving level. At constant dollars, that is a 10× larger thinking budget:
10× longer chains, 10× more best-of-N samples, 10× deeper search. Before
reasoning models, optimization saved money; after, it *buys capability* —
that reframing is the module's point.

**2. Best-of-N vs self-consistency vs verifier-guided search.**
- **Best-of-N**: sample N full answers, a verifier/reward model picks one.
  Cost: N× decode + N cheap scoring passes. Wins when a good verifier exists
  and answers are short (code + tests is the ideal case).
- **Self-consistency**: sample N chains-of-thought, majority-vote the final
  answer. Cost: N× decode, no verifier needed. Wins on problems with a
  checkable short answer (math word problems) where agreement correlates
  with correctness; useless for open-ended prose.
- **Verifier-guided search** (beam/tree/MCTS over *steps*, process reward
  model): scores partial reasoning and prunes early, so compute concentrates
  on promising branches. Highest complexity, needs a step-level (process)
  verifier, but wins on long-horizon problems where most of N independent
  samples would waste their budget on doomed paths — Snell et al. show
  search beats best-of-N at matched compute when the verifier is good.

**3. Which prior modules compound most for long CoT?**
Reasoning is decode-heavy — thousands of output tokens against a short-ish
prompt — so decode-side levers stack multiplicatively: **KV-cache mechanics
+ its shrinkage** (Modules 2, 6: at 10k+ thinking tokens the cache read *is*
the step; GQA/MLA and paged blocks keep it feasible), **speculative
decoding** (Module 8: long CoT is exactly the predictable, low-entropy prose
where drafts hit high acceptance — a pure-latency 1.5–3× on the longest
part), **continuous batching + prefix caching** (Modules 7, 9: best-of-N is N
sequences sharing one prompt — the prefix is cached once and N samples batch
almost free). FlashAttention (M4) matters as chains push contexts long;
quantization (M5) frees the VRAM those giant caches occupy.

**4. What is budget forcing?**
The s1 trick: control thinking length at decode time — truncate by forcing
the end-of-thinking delimiter when the cap is hit, or *extend* by suppressing
it and appending "Wait" to make the model re-examine. It turns "think about
it" (unbounded, unpredictable cost) into a first-class knob: accuracy scales
with the enforced budget, cost becomes predictable per request, and operators
can expose tiers (fast/cheap vs deep/expensive) from a single model.

**5. Tuning vLLM for reasoning vs chat.**
Chat: short-decode, TTFT- and ITL-sensitive → moderate batch caps, chunked
prefill for snappy first tokens, prefix caching for the system prompt.
Reasoning: outputs of 1k–30k tokens, decode-ratio ≈ everything, users
tolerate seconds of TTFT → provision for **KV capacity, not prompt
throughput**: raise `gpu_memory_utilization` and `max_model_len`, budget KV
via the Module 2 formula (a 10k-token chain of a GQA-8 model ≈ 1.25 GB —
that, not weights, caps concurrency), consider KV quantization; enable
speculative decoding (huge on long predictable chains, and the server runs
below compute saturation at these context lengths); prefix caching is
mandatory if you run best-of-N/self-consistency (N samples share the whole
prompt); relax ITL SLOs in the scheduler in exchange for larger token
budgets per step.
