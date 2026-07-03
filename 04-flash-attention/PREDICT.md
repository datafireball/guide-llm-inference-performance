# Predict before you run — Module 4

Standard attention at sequence length n materializes the [n, n] score matrix
in HBM: write it, read it for softmax, write softmax, read it again for @V.

## P1. Bytes of the score matrix

batch 8 · 16 heads · fp16, per head one [n, n]:

- n = 2048: score-matrix bytes ≈ __________ GB
- n = 8192: ≈ __________ GB — will the MATH backend survive on 24 GB
  alongside q/k/v and workspace?

## P2. Traffic ratio

FlashAttention reads q/k/v once and writes o once — O(n·d) traffic — vs
O(n²) for the materialized path.

- At n = 4096, d = 64: predicted traffic ratio MATH : FLASH ≈ __________
- Do you expect the *time* ratio to match the traffic ratio? What else
  (tensor-core utilization, softmax fusion) moves it?

## P3. Model-level reality check

gpt2 decode with a 512-token prompt: prefill touches attention over 512
tokens ONCE; then 200 decode steps each attend over ~1 token of query.

- Will end-to-end tok/s improve a lot or a little from eager → sdpa? Why is
  the *kernel* microbench so much more dramatic than the *model* bench here?
- Name the two workload knobs that would make flash matter enormously
  end-to-end.

## After running

Fill in the measured table rows for MATH vs FLASH and reconcile each line
with P1/P2. The 8192-row OOM (if you got one) is P1's prediction coming true.
