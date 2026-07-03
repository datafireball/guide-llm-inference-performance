# Module 8 — Answer Key

Measured (3090, greedy, k=4): target-alone gpt2-large **47.8 tok/s** (TPOT
20.9 ms) → speculative (distilgpt2 draft) **71.0 tok/s** (14.1 ms) = **1.48×**,
with **mean accepted ≈ 3.2** tokens per pass.

## Explain-it-back

**1. Why can the target verify k tokens in one pass, and why is that cheap?**
Causality: feeding [seq + k proposals] in one forward gives logits at every
position, where the logits at position s−1+i depend only on tokens < s+i —
exactly the distribution the target *would* have produced at decode step i.
So one pass yields all k verdicts (this is the same parallelism as prefill).
It's cheap because decode is bandwidth-bound: the pass streams the weights
**once** whether it processes 1 token or k+1 — the extra columns ride the
same weight-read almost free. k decode steps = k weight-reads; one verify =
one.

**2. The acceptance rule, and why the distribution is preserved.**
Greedy case (what you implemented): accept the longest prefix where
draft == target-argmax; at the first mismatch emit the target's own argmax;
if all k match, emit the target's k+1-th argmax as a bonus. Every emitted
token is *the* token target-alone greedy would have emitted — bit-identical
output, which the exercise test enforces. Sampling case (Leviathan/Chen):
accept proposal x with probability min(1, p_target(x)/p_draft(x)); on
rejection, resample from the residual max(0, p_target − p_draft)
renormalized. Summing the two paths: accepted mass + residual mass =
p_target exactly — the output distribution is provably unchanged, not
approximately.

**3. What sets the speedup, and what makes a good draft?**
Tokens/round = (accepted a) + 1, cost/round = k·c + 1 target-passes (c =
draft/target cost ratio) → speedup ≈ (a+1)/(1+kc). So it's acceptance rate vs
draft cost — and they fight: a bigger draft agrees more (higher a) but costs
more (higher c). Good drafts maximize *agreement per microsecond*: same
tokenizer/family as the target, distilled from it, tiny (≤1/10 cost). Note c
is a *wall-clock* ratio: at batch 1 a tiny draft is launch-bound, so its real
c is far worse than its parameter ratio — the gap between our predicted 2.9×
and measured 1.48× lives exactly there.

**4. Medusa vs EAGLE.**
Both delete the separate draft model. **Medusa** bolts extra decoding heads
onto the target that predict positions t+2, t+3, … *in parallel* from the
same hidden state — cheap (one forward gives all proposals) but the heads
don't condition on each other, so accuracy fades with depth; tree-attention
verifies many candidate branches at once. **EAGLE** runs a single lightweight
*autoregressive* head over the target's last hidden features, drafting
sequentially in feature space — proposals condition on previous proposals, so
acceptance is much higher than Medusa's at slightly higher draft cost;
current best speedups (~2.5–4×) come from this family.

**5. Why does it help at low load but not a saturated server?**
Speculation converts spare *compute* into fewer weight-reads per token. At
low load (small batch) decode is bandwidth-bound with idle ALUs — verify-k is
nearly free, pure latency win. A saturated continuous-batching server is
already compute-bound: every FLOP is spoken for, and verifying k tokens per
sequence multiplies compute per emitted token (including work for rejected
tokens). It can't raise the compute-roofline throughput ceiling — it can only
spend headroom, and a saturated server has none. Hence engines enable it for
latency SLOs, not for max-throughput batch jobs.

## PREDICT.md — worked arithmetic

**P1. Cost model** (c ≈ 1/9, k=4 → denominator 1 + 4/9 = 1.444):
- a=2: 3/1.444 ≈ **2.08×** · a=3: 4/1.444 ≈ **2.77×**.
- Break-even: (a+1)/1.444 = 1 → a ≈ **0.44** — even mostly-wrong drafts pay,
  because the always-emitted bonus token means a round never yields < 1.

**P2. Predictions vs measured.**
Measured a ≈ **3.2** of 4 (distilgpt2 agrees with gpt2-large on ~80% of
generic-prose steps — same family, same tokenizer). Formula: (3.2+1)/1.444 ≈
**2.9×** predicted; measured **1.48×**. The residual is everything c=1/9
hides: distilgpt2's *wall-clock* step is launch-bound, not 9× cheaper (more
like c ≈ 0.2–0.3 at batch 1 → prediction drops to ~2×); the verify pass over
seq+k without a KV cache is pricier than one cached step; Python
orchestration per round. k=8: **worse here** — with a≈3.2 the chain usually
breaks by position 4, so positions 5–8 are almost always discarded draft
work; larger k only pays when per-position acceptance is very high (the
expected accepted prefix saturates at ~(1/(1−p)) − 1 for per-token agreement
p). EAGLE attacks c (feature-level head ≈ free draft); Medusa also attacks c
but at lower a; a better-matched draft attacks a.

**P3. Where exactness silently breaks** (both caught by
`test_output_identical_to_target_alone`):
1. Off-by-one in verify indexing — reading logits[s+i] instead of
   logits[s−1+i] checks proposal i against the wrong conditional; output
   diverges from target-alone.
2. Bonus-token bugs — emitting the target's token at the *wrong* position
   after a rejection (e.g. conditioned on the rejected token), or skipping
   the bonus on total rejection, or keeping draft tokens past the first
   mismatch. More subtle in production: numerics differing between the
   verify pass and a plain decode pass (batching/cache layout changing
   reduction order) flipping a near-tie argmax — Module 1a, Q5.
