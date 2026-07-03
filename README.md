# LLM Inference Performance — A Hands-On Curriculum

> Become an expert in **LLM inference** (not training), from the most fundamental
> level up. Start with a naive language model on CPU, then layer on one technique
> at a time and **watch tokens/sec climb, step by step** — so the progression of
> *ideas* maps onto a progression of *measured speed*.

For every technique you get three things:

1. **Runnable code** you can execute and read (mostly on your local RTX 3090; Modal for big-GPU/FP8/multi-GPU).
2. **The original paper + GitHub repo** that introduced it.
3. **Industry best practices** — to the depth where you can confidently explain *how* and *why* it works.

The backbone is **Sebastian Raschka's** ecosystem — the book *Build a Large Language
Model (From Scratch)* and its repo [`rasbt/LLMs-from-scratch`](https://github.com/rasbt/LLMs-from-scratch)
(with its rich bonus materials), the companion *Build a Reasoning Model (From Scratch)*
[`rasbt/reasoning-from-scratch`](https://github.com/rasbt/reasoning-from-scratch), and
his blog — extended outward to the canonical papers and the production serving
stacks (vLLM, SGLang, TensorRT-LLM, llama.cpp) that define the field.

---

## The through-line: one benchmark, every technique

Raschka's own bonus material already tells the core story. His
[`ch05/11_qwen3`](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3)
folder benchmarks the same model under a progression of optimizations, e.g. on an **A100**:

| Variant | tok/s (A100, 0.6B, 150 tok) |
|---|---:|
| Regular (naive) | 26 |
| `torch.compile` | 107 |
| KV cache | 25 |
| KV cache + compiled | 90 |
| Batched (size 8, compiled) | **351** |

And his [`ch04/03_kv-cache`](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache)
folder on an **M4 CPU** (200 tokens): **27 → 144 → 166 tok/s** (naive → KV cache → optimized KV cache).

We reproduce these locally and **build the rest of the ladder around them** — FlashAttention,
quantization, KV-cache-shrinking attention variants, PagedAttention/continuous batching,
speculative decoding, distributed serving — logging every run into one CSV so the final
chart is the whole story in one image.

```
┌──────────┐   KV      ┌──────────┐  compile  ┌──────────┐  flash   ┌──────────┐
│  naive   │  cache    │  cached  │  + fused  │ compiled │  attn    │  faster  │  ...
│  ~27 t/s │ ───────▶  │ ~144 t/s │ ────────▶ │ ~107 t/s │ ───────▶ │   ...    │ ───▶ batched/paged → 100s–1000s t/s
└──────────┘   5×      └──────────┘   GPU     └──────────┘          └──────────┘
```

---

## How to use this repo

This is a **notebook-first** curriculum, in the spirit of Raschka's books: each
module is a Jupyter notebook that narrates the concept, **runs real benchmarks
inline**, and embeds **interactive, step-through visualizations driven by the
data from your own runs**.

```bash
# 0. one-time setup: env + clone upstream repos + build notebooks + render viz posters
bash 00-foundations/setup.sh

# 1. open the notebooks and work top to bottom
uv run jupyter lab            # open 00-foundations/00_foundations.ipynb, then 01, 02, ...
```

Inside each notebook you'll:
- read the concept, then **run cells** that measure real tokens/sec (logged to `results/progression.csv`);
- see the mechanism as an **interactive visualization** — e.g. step the KV-cache fill token by token, scrub the attention heatmap over real GPT-2 weights, drag sliders that recompute the KV-cache size live;
- answer the **explain-it-back** questions (your knowledge check).

Every module folder also keeps a short `README.md` (concept + papers + questions)
as a quick GitHub-browsable index — the notebook is the hands-on experience.

### The visualizations

Built as self-contained HTML/JS (no external libs, offline), embedded via
iframe-`srcdoc` so the interactivity works in JupyterLab, VS Code, and nbviewer.
They live in [`viz/`](viz/) and are driven by real run data:

```python
import viz
viz.show("kv_cache_fill", data=snapshot)   # inline, interactive, step-through
viz.list_components()                        # the full catalog
```

| Module | Interactive visualization(s) |
|---|---|
| 0 Foundations | roofline explorer · prefill-vs-decode timeline |
| 1 Naive | **QKV attention** (real GPT-2) · causal mask · O(n²) recompute |
| 2 KV cache | KV-cache fill (naive vs cached, step-through) |
| 3 Compile | eager-vs-compiled kernel timeline |
| 4 FlashAttention | tiling + online-softmax, HBM-traffic counter |
| 5 Quantization | bit-width number line, memory + ceiling |
| 6 Attention variants | MHA/GQA/MQA/MLA head-sharing (live formula) |
| 7 Batching | continuous batching · PagedAttention paging |
| 8 Speculative | draft/verify accept-reject step-through |
| 9 Distributed | tensor vs pipeline parallelism · disaggregation |
| 10 Reasoning | best-of-N test-time-scaling curve |
| ★ Capstone | the full tokens/sec progression dashboard |

A static PNG poster of each is exported to `viz/posters/` (via
`uv run python -m viz.export_posters`) so the notebooks look right on GitHub/nbviewer
before you run anything.

---

## Metrics (defined once, used everywhere) — see `00-foundations`

| Metric | Meaning | Bound by |
|---|---|---|
| **Throughput** (tok/s) | decode tokens / decode second — the headline number | memory bandwidth |
| **TTFT** | time to first token | prefill (compute) |
| **TPOT / ITL** | time per output token / inter-token latency | decode (bandwidth) |
| **Total tok/s** | all new tokens / total wall time — the number batching moves | scheduler + memory |
| **Peak mem / KV size** | GPU memory ceiling | model + KV cache |

**The single most important mental model:** autoregressive **decode is
memory-bandwidth bound** (one token at a time, weights streamed from HBM per step),
while **prefill is compute bound** (all prompt tokens in parallel). Almost every
technique in this curriculum is a different answer to *"how do I move fewer bytes
per generated token?"* — that's why they work.

---

## Curriculum map

| # | Module | Technique | Headline effect | Origin |
|---|---|---|---|---|
| 0 | [`00-foundations`](00-foundations/) | Setup, metrics, roofline mental model | — | Pope et al. 2022 |
| 1 | [`01-naive-baseline`](01-naive-baseline/) | Naive CPU generation (recompute all attention) | the floor (~27 t/s) | *Attention Is All You Need* |
| 2 | [`02-kv-cache`](02-kv-cache/) | KV cache (+ pre-alloc, sliding window) | **~5×** (27→144→166) | Raschka blog; Pope et al. |
| 3 | [`03-compile-cudagraphs`](03-compile-cudagraphs/) | `torch.compile`, CUDA graphs, fusion | ~4× (GPU) | gpt-fast; PyTorch blog |
| 4 | [`04-flash-attention`](04-flash-attention/) | IO-aware attention (FlashAttention 1/2/3) | prefill + long-ctx | Dao et al. 2022–24 |
| 5 | [`05-quantization`](05-quantization/) | INT8/INT4 (GPTQ/AWQ/bnb), GGUF, FP8 | mem↓, tok/s↑ | Dettmers/Frantar/Lin |
| 6 | [`06-attention-variants`](06-attention-variants/) | MQA→GQA→MLA, sliding window, KV sharing | shrink KV cache | Shazeer/Ainslie/DeepSeek |
| 7 | [`07-batching-paged-vllm`](07-batching-paged-vllm/) | Continuous batching + PagedAttention (vLLM) | **10–24×** throughput | Orca; Kwon et al. 2023 |
| 8 | [`08-speculative-decoding`](08-speculative-decoding/) | Speculative / Medusa / EAGLE | 2–3× latency | Leviathan/Chen 2023 |
| 9 | [`09-serving-distributed`](09-serving-distributed/) | Stacks + TP/PP, prefix cache, disaggregation | scale-out | Megatron; SGLang; DistServe |
| 10 | [`10-reasoning-inference`](10-reasoning-inference/) | Inference-time scaling for reasoning | quality↔latency | Raschka reasoning book |
| ★ | [`capstone`](capstone/) | The full progression dashboard | the whole story | — |

---

## Anchor resources (bookmark these)

**Sebastian Raschka**
- Book: *Build a Large Language Model (From Scratch)* — Manning, 2024 · repo [`rasbt/LLMs-from-scratch`](https://github.com/rasbt/LLMs-from-scratch)
- Book: *Build a Reasoning Model (From Scratch)* — Manning, 2025 · repo [`rasbt/reasoning-from-scratch`](https://github.com/rasbt/reasoning-from-scratch)
- Blog: [*Understanding and Coding the KV Cache in LLMs from Scratch*](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) (2025-06-17)
- Newsletter: [Ahead of AI](https://magazine.sebastianraschka.com/)

**The field's canonical inference references**
- Pope et al., [*Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102) (2022) — the roofline/latency mental model
- Kwon et al., [*Efficient Memory Management for LLM Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (vLLM, SOSP 2023)
- Dao et al., [*FlashAttention*](https://arxiv.org/abs/2205.14135) (2022) & [FA-2](https://arxiv.org/abs/2307.08691)
- [gpt-fast](https://github.com/pytorch-labs/gpt-fast) — minimal, fast PyTorch decoder (best-practices reference implementation)
- Hugging Face, [*LLM Inference at scale with vLLM / optimization guide*](https://huggingface.co/docs/transformers/main/en/llm_optims)

Per-module READMEs list the rest, pinned to each technique.

---

## Hardware

- **Local RTX 3090 (24 GB) + CPU** — Modules 0–6, 8, most of 7.
- **Modal (A100/H100, multi-GPU)** — FP8 (M5), large-scale batching/PagedAttention (M7),
  TensorRT-LLM + tensor/pipeline parallel + prefill/decode disaggregation (M9).
  Each such module ships a `modal_run.py` wrapping the same `bench/` harness for
  reproducible A100/H100/L4 tiers.

## Repo layout

```
bench/         # measurement core: harness (tok/s, TTFT, mem, CSV) + models.py (reusable loops) + plot.py
viz/           # the visualization library: render.py (iframe-srcdoc), theme.css, components/*.html, data/, posters/
NN-*/          # one folder per module: the notebook (NN_name.ipynb) + a short README index
capstone/      # the interactive progression dashboard notebook
results/       # progression.csv — every run appends a comparable row
external/       # git-cloned Raschka + gpt-fast repos (setup.sh; git-ignored)
```

## Status

Complete and runnable: the measurement core (`bench/`), the visualization toolchain
(`viz/`, self-contained + data-driven), all 12 module notebooks, and the full
interactive visualization catalog. Modules 1–2 (CPU baseline → KV cache) run offline
on any machine and validate the rig; GPU/serving modules use the 3090 and Modal.
