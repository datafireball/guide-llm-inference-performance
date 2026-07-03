# Predict before you run — Module 6

The bench runs ONE decode step of attention (q_len=1) against a 16384-token
cache, 32 query heads, head_dim 128, fp16, varying only n_kv_heads.

## P1. Bytes read per step

KV bytes = 2 · n_kv · 128 · 16384 · 2 bytes:

- MHA (32): ______ MB    GQA-8: ______ MB    MQA (1): ______ MB

## P2. Time, if reads dominate

At 834 GB/s (your measured bandwidth), time to read those bytes:

- MHA: ______ µs    GQA-8: ______ µs    MQA: ______ µs
- Will measured speedups be exactly 4× / 32×? What fixed costs (q·k math,
  kernel launch, the softmax) stop the scaling at small KV sizes?

## P3. The capacity story (the one that matters commercially)

24 GB card, gpt2-scale server aside — take Llama-3-8B, fp16 weights 16 GB,
8 GB left for KV. Sessions at 4096 ctx each:

- With MHA (32 kv heads, 2 GB/session): ______ concurrent sessions
- With GQA-8 (0.5 GB/session): ______ sessions
- That ratio is why every model since 2023 ships GQA. What does DeepSeek's
  MLA (latent KV ≈ 1.05 GB at 8192 in the bench table, ~an MQA-sized cache
  with near-MHA quality) buy on top?

## After running

Compare measured ms/step against P2. Then answer: why do KV-shrinking
variants have to be baked in at PRETRAINING time, unlike every other
technique in this curriculum? (One exception: post-hoc uptraining like
GQA-distillation — what did Ainslie et al. actually do?)
