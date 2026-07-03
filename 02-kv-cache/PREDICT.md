# Predict before you run — Module 2

## P1. Work removed

Module 1's loop re-forwarded `n_prompt + k` tokens at step *k*; the cached loop
forwards **1**. For 200 tokens from a 13-token prompt:

- Compute ratio naive : cached ≈ __________ : 1
- Do you expect throughput to improve by that same ratio? What overheads
  *don't* shrink when you cache K/V? (Python loop, layernorms per token,
  memory traffic for weights...)

## P2. What the cache costs

KV bytes = 2 · layers · n_kv_heads · head_dim · seq_len · batch · dtype_bytes

GPT-2 (12 layers, 12 heads, head_dim 64, fp32) at seq_len 213:

- KV cache size: __________ MB  (tiny — this is why gpt2 doesn't feel it)

Llama-3-8B (32 layers, **8 KV heads** — it uses GQA, head_dim 128, fp16) at 4096:

- Per token: __________ KB → at 4096 tokens: __________ MB
- At batch 64: __________ GB. Compare to an 80 GB H100 after 16 GB of weights.
  (This number is why Modules 5-7 exist.)

## P3. Your predictions

- KV-cache CPU throughput: __________ tok/s (Module 1 measured: ______)
- KV-cache 3090 throughput: __________ tok/s
- Raschka saw 27 → 144 on an M4. Will your CPU ratio be bigger or smaller, and
  what does the answer depend on?

## After running

Measured vs. predicted, and one paragraph: where did the remaining time go,
now that redundant compute is gone? (That answer is Module 3's opening line.)
