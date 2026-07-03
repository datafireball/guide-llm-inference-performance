# Predict before you run — Module 8

Target gpt2-large (774M), draft distilgpt2 (82M) — a 9.4× parameter ratio.
Greedy, k=4.

## P1. The cost model

Let c = draft-step cost / target-step cost ≈ 1/9 (parameter ratio, roughly).
Each round: k draft steps + 1 target verify pass (≈ 1 target step for small
k) and yields (accepted + 1) tokens.

- If mean accepted = a, tokens per target-step-equivalent ≈
  (a + 1) / (1 + k·c). For a = 2: ______   for a = 3: ______
- Break-even acceptance (speedup = 1×) at k=4, c=1/9: a ≈ ______

## P2. Your predictions

- Mean accepted per round (0..4) for distilgpt2 proposing for gpt2-large on
  generic English prose: ______
- End-to-end speedup over target-alone: ______×
- k=8 instead of 4: better or worse here? What's the failure mode of large k
  when the draft is weak?

## P3. The guarantee

Speculative decoding's selling point is EXACTNESS: output identical to the
target alone (greedy case; distribution-identical with sampling, via the
modified rejection rule).

- Where could an implementation silently break exactness? List two bugs the
  test in exercise_spec.py would catch.

## After running

bench.py prints mean accepted/pass. Plug it back into P1's formula — does
predicted speedup match measured? The residual is overhead the formula
ignores (draft KV management, the k+1-token verify being pricier than one
step, Python). How would EAGLE/Medusa change c and a respectively?
