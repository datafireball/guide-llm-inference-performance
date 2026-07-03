# Module 5 — Quantization

> ▶ **Work through this module in the notebook:** [`05_quantization.ipynb`](05_quantization.ipynb) — runnable cells (real tokens/sec) + interactive, step-through visualizations.
> Static previews live in [`../viz/posters/`](../viz/posters/). This README is the quick index; the notebook is the experience.

**Goal:** make the weights (and optionally KV cache / activations) *smaller* so you
move fewer bytes per token — directly raising the bandwidth ceiling from Module 0 —
and fit bigger models on the 3090.

---

## Concept

Decode tok/s ≈ `bandwidth / bytes_read_per_token`, and most of those bytes are the
model weights. **Quantization** stores weights in fewer bits (fp16 → int8 → int4,
or fp8) so each weight-read moves 2–4× fewer bytes. A 7B model: 14 GB (fp16) →
7 GB (int8) → **3.5 GB (int4)**. The ceiling roughly doubles/quadruples, and the
model now fits with room for a bigger KV cache / batch.

The catch is **accuracy**: naive rounding hurts. The field's methods differ in *how*
they preserve quality:

| Method | Idea | Bits | Where used |
|---|---|---|---|
| **LLM.int8()** | keep outlier channels in fp16, rest int8 | 8 | `bitsandbytes` |
| **GPTQ** | second-order (Hessian) error-minimizing rounding, layer by layer | 4 | AutoGPTQ, vLLM |
| **AWQ** | protect the ~1% salient weights by per-channel scaling | 4 | AutoAWQ, vLLM |
| **SmoothQuant** | migrate activation outliers into weights so both quantize (W8A8) | 8/8 | serving |
| **GGUF k-quants** | block-wise mixed-bit for CPU/edge (`Q4_K_M`, ...) | 2–8 | llama.cpp |
| **FP8** | native 8-bit float on Hopper/Ada (E4M3) | 8 | H100/4090, vLLM, TensorRT-LLM |

**Weight-only** (GPTQ/AWQ/int4) helps *decode* (bandwidth). **Weight+activation**
(SmoothQuant/FP8) also speeds *prefill/compute* via faster tensor-core math.
**KV-cache quantization** (int8/fp8 KV) shrinks the *other* big byte source.

## Why it's faster

Fewer bytes per weight-read → higher bandwidth-bound ceiling. On Ada/Hopper, int4/int8/fp8
also unlock faster tensor-core throughput. And smaller weights leave VRAM for larger
batches (Module 7 multiplies that into throughput).

> The runnable code lives in the notebook (see banner above); the papers & self-check below are the reference layer.

## Original sources

- Dettmers et al., [*LLM.int8()*](https://arxiv.org/abs/2208.07339) (2022) + [`bitsandbytes`](https://github.com/bitsandbytes-foundation/bitsandbytes).
- Frantar et al., [*GPTQ*](https://arxiv.org/abs/2210.17323) (2022) + [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ).
- Lin et al., [*AWQ*](https://arxiv.org/abs/2306.00978) (2023) + [AutoAWQ](https://github.com/casper-hansen/AutoAWQ).
- Xiao et al., [*SmoothQuant*](https://arxiv.org/abs/2211.10438) (2022).
- Dettmers et al., [*QLoRA / NF4*](https://arxiv.org/abs/2305.14314) (2023) — the nf4 dtype.
- [`ggerganov/llama.cpp`](https://github.com/ggerganov/llama.cpp) — GGUF + k-quants, the CPU/edge standard.

## Explain-it-back

1. Why does weight-only int4 help *decode* throughput but do little for a compute-bound *prefill*?
2. What's the "outlier" problem in LLM activations, and how do LLM.int8(), AWQ, and SmoothQuant each handle it differently?
3. GPTQ vs AWQ in one sentence each — what does each minimize/protect?
4. Why can quantization *increase* throughput beyond just the byte ratio once you factor in batching (Module 7)?
5. When would you reach for GGUF/llama.cpp over GPTQ+vLLM?

## Next → `06-attention-variants/`
