"""Generate the 12 module notebooks from the module READMEs + injected viz/bench cells.

Each notebook = the README's narrative (concept/why) as markdown, then a live
"Visualize it" section (poster image + `viz.show(...)`), then a "Run the benchmark"
section that executes real code via bench.harness + bench.models and logs to
results/progression.csv, then re-renders the hero viz with REAL exported data, then
the README's sources + explain-it-back tail.

    uv run python scripts/build_notebooks.py

Emits raw nbformat-4 JSON (no nbformat dependency). Idempotent — safe to re-run.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# cell helpers
# --------------------------------------------------------------------------- #
def _src(text: str) -> list[str]:
    lines = text.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _src(text.strip("\n"))}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": _src(text.strip("\n"))}


SETUP = code(
    "# Put the repo root on sys.path and make it the working dir so viz/ and\n"
    "# results/progression.csv resolve no matter where the kernel started.\n"
    "import sys, os, pathlib\n"
    "p = pathlib.Path.cwd()\n"
    "while not (p / 'pyproject.toml').exists() and p != p.parent:\n"
    "    p = p.parent\n"
    "os.chdir(p); sys.path.insert(0, str(p))\n"
    "import viz\n"
    "print('repo root:', p)"
)


def poster(name: str, caption: str) -> dict:
    return md(f"### 🎬 {caption}\n\n"
              f"![{name}](../viz/posters/{name}.png)\n\n"
              f"*Static poster — run the cell below for the interactive, step-through version.*")


def split_readme(text: str, run_markers: list[str], tail_markers: list[str]) -> tuple[str, str]:
    """Return (intro, tail): intro = before first run marker; tail = from first tail marker."""
    def first_idx(markers):
        idxs = [text.find(m) for m in markers if text.find(m) != -1]
        return min(idxs) if idxs else -1
    ri = first_idx(run_markers)
    ti = first_idx(tail_markers)
    intro = text[:ri].strip() if ri != -1 else (text[:ti].strip() if ti != -1 else text.strip())
    tail = text[ti:].strip() if ti != -1 else ""
    return intro, tail


RUN_MARKERS = ["## Run it", "## Run it / study it", "## Run it (Modal)",
               "## Run / study it", "## Build the chart", "## The optimization ladder"]
TAIL_MARKERS = ["## Original sources", "## Explain-it-back", "## Final self-check",
                "## The narrative you should be able to give"]


# --------------------------------------------------------------------------- #
# per-module definitions: dir, notebook name, viz + benchmark cells
# --------------------------------------------------------------------------- #
def workflow_cell(module_dir: str, exercise: str | None) -> dict:
    steps = [f"1. **Predict** — fill in [`PREDICT.md`]({'' if exercise else ''}PREDICT.md) "
             f"*before* running anything (roofline arithmetic first, experiments second)."]
    if exercise:
        steps.append(f"2. **Implement** — `{exercise}` (skeleton with correctness tests: "
                     f"`uv run pytest {module_dir}/test_exercise.py -q`). "
                     f"Solutions live on the `solutions` branch — after a real attempt.")
    steps.append(f"{len(steps) + 1}. **Measure** — run the benchmark below / "
                 f"`{module_dir}/bench.py`, and reconcile measured vs predicted.")
    steps.append(f"{len(steps) + 1}. **Explain** — answer Explain-it-back at the bottom; "
                 f"check `ANSWERS.md` (solutions branch).")
    return md("### How to work this module\n\n" + "\n".join(steps))


def build(module_dir: str, nb: str, viz_top: list, bench_cells: list,
          viz_bottom: list = None, run_markers=None, tail_markers=None,
          exercise: str | None = None, has_predict: bool = False):
    d = ROOT / module_dir
    readme = (d / "README.md").read_text() if (d / "README.md").exists() else f"# {module_dir}"
    intro, tail = split_readme(readme, run_markers or RUN_MARKERS, tail_markers or TAIL_MARKERS)

    cells = [md(intro)]
    if has_predict or exercise:
        cells.append(workflow_cell(module_dir, exercise))
    cells.append(SETUP)
    if viz_top:
        cells.append(md("## Visualize the concept"))
        for comp, cap, showcode in viz_top:
            cells.append(poster(comp, cap))
            cells.append(code(showcode))
    if bench_cells:
        cells.append(md("## Run it — real numbers"))
        for c in bench_cells:
            cells.append(code(c) if isinstance(c, str) else c)
    if viz_bottom:
        cells.append(md("## Step through the real run"))
        for comp, cap, showcode in viz_bottom:
            cells.append(poster(comp, cap))
            cells.append(code(showcode))
    if tail:
        cells.append(md(tail))

    doc = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    out = d / nb
    out.write_text(json.dumps(doc, indent=1))
    print(f"  ✓ {out.relative_to(ROOT)}  ({len(cells)} cells)")
    return out


# --------------------------------------------------------------------------- #
# the 12 notebooks
# --------------------------------------------------------------------------- #
def main():
    print("Building module notebooks...")

    build("00-foundations", "00_foundations.ipynb",
          viz_top=[
              ("roofline", "The roofline — why decode is memory-bandwidth-bound",
               'viz.show("roofline")'),
              ("prefill_decode", "Prefill (parallel, compute-bound) vs decode (sequential, bandwidth-bound)",
               'viz.show("prefill_decode")'),
          ],
          bench_cells=[
              "# The shared harness works with any backend. Quick self-test (fake backend, no model):\n"
              "from bench.harness import benchmark_generate, log_result\n"
              "import time\n"
              "def fake_step():\n"
              "    time.sleep(0.02)\n"
              "    for _ in range(31): time.sleep(0.004)\n"
              "    return 16, 32, 0.02\n"
              'res = benchmark_generate(fake_step, label="selftest", module="bench", iters=3, model="fake")\n'
              "print(res.pretty())"
          ])

    build("01-naive-baseline", "01_naive_baseline.ipynb",
          viz_top=[
              ("qkv_attention", "Self-attention with REAL GPT-2 weights (the QKV explainer)",
               '# renders sample attention now; the benchmark section below swaps in real GPT-2 weights\n'
               'viz.show("qkv_attention")'),
              ("causal_mask", "Causal mask — why token i only sees keys ≤ i (this is what lets us cache)",
               'viz.show("causal_mask")'),
          ],
          bench_cells=[
              "from bench.harness import benchmark_generate, log_result\n"
              "from bench.models import load_hf_model, naive_generate, as_step\n"
              'model, tok, device = load_hf_model("gpt2", device="cpu")\n'
              'ids = tok("In the beginning, the universe was", return_tensors="pt").input_ids.to(device)\n'
              'res = benchmark_generate(as_step(naive_generate, model, ids, 60),\n'
              '        label="naive-cpu", module="01-naive-baseline", device=device, model="gpt2",\n'
              '        iters=2, warmup=1, notes="full recompute every step")\n'
              "print(res.pretty()); log_result(res)",

              "# Export REAL GPT-2 attention for the QKV visualizer, and a real token trace for recompute:\n"
              "from bench.models import export_attention, export_kv_cache_fill, naive_generate\n"
              'attn = export_attention("gpt2", "The cat sat on the mat", layer=0, device="cpu")\n'
              'viz.save_data("qkv_attention", attn)\n'
              'trace = export_kv_cache_fill(tok, naive_generate(model, ids, 20), model="gpt2")\n'
              'viz.save_data("autoregressive_recompute", trace)\n'
              "print('exported real data for qkv_attention + autoregressive_recompute')",
          ],
          viz_bottom=[
              ("qkv_attention", "Real GPT-2 attention (re-rendered with the data you just exported)",
               'viz.show("qkv_attention", data=attn)'),
              ("autoregressive_recompute", "Naive recompute — O(n²) work, over your real token trace",
               'viz.show("autoregressive_recompute", data=trace)'),
          ])

    build("02-kv-cache", "02_kv_cache.ipynb",
          viz_top=[
              ("kv_cache_fill", "KV cache fill — naive recompute vs cached, step by step",
               'viz.show("kv_cache_fill")'),
          ],
          bench_cells=[
              "from bench.harness import benchmark_generate, log_result\n"
              "from bench.models import load_hf_model, kv_cache_generate, naive_generate, as_step, export_kv_cache_fill\n"
              'model, tok, device = load_hf_model("gpt2", device="cpu")\n'
              'ids = tok("In the beginning, the universe was", return_tensors="pt").input_ids.to(device)\n'
              "# Compare naive vs KV cache on the SAME model — the diff is the whole technique:\n"
              'naive = benchmark_generate(as_step(naive_generate, model, ids, 60),\n'
              '        label="naive-cpu", module="01-naive-baseline", device=device, model="gpt2", iters=2)\n'
              'cached = benchmark_generate(as_step(kv_cache_generate, model, ids, 60),\n'
              '        label="kv-cache", module="02-kv-cache", device=device, model="gpt2", iters=2)\n'
              'print(naive.pretty()); print(cached.pretty())\n'
              'print(f"\\nKV-cache speedup: {cached.throughput_tok_s / naive.throughput_tok_s:.2f}x")\n'
              "log_result(cached)",

              "# Re-render the KV-cache viz stepping through YOUR real generated tokens:\n"
              'snap = export_kv_cache_fill(tok, kv_cache_generate(model, ids, 24), model="gpt2")\n'
              'viz.save_data("kv_cache_fill", snap)\n'
              'viz.show("kv_cache_fill", data=snap)',
          ])

    build("03-compile-cudagraphs", "03_compile.ipynb",
          viz_top=[("kernel_timeline", "Eager (many tiny kernels + launch gaps) vs compiled (fused)",
                    'viz.show("kernel_timeline")')],
          bench_cells=[
              "import torch\n"
              "from bench.harness import benchmark_generate, log_result\n"
              "from bench.models import load_hf_model, kv_cache_generate, as_step\n"
              'dev = "cuda" if torch.cuda.is_available() else "cpu"\n'
              'model, tok, device = load_hf_model("gpt2", device=dev)\n'
              'ids = tok("In the beginning, the universe was", return_tensors="pt").input_ids.to(device)\n'
              'eager = benchmark_generate(as_step(kv_cache_generate, model, ids, 60),\n'
              '        label="kv-cache-eager", module="03-compile-cudagraphs", device=device, model="gpt2", iters=2)\n'
              "print(eager.pretty()); log_result(eager)\n"
              'print("\\nCompiling (first call is slow; harness warms up)...")\n'
              "compiled = torch.compile(model)\n"
              'comp = benchmark_generate(as_step(kv_cache_generate, compiled, ids, 60),\n'
              '        label="kv-cache-compiled", module="03-compile-cudagraphs", device=device, model="gpt2",\n'
              '        warmup=2, iters=2)\n'
              'print(comp.pretty()); log_result(comp)\n'
              'print(f"\\ncompile speedup: {comp.throughput_tok_s / eager.throughput_tok_s:.2f}x '
              '(largest on small models / GPU)")',
          ])

    build("04-flash-attention", "04_flash_attention.ipynb",
          viz_top=[("flash_tiling", "Naive O(n²) HBM matrix vs FlashAttention O(n) tiling + online softmax",
                    'viz.show("flash_tiling")')],
          bench_cells=[
              "# Micro-benchmark the attention op: math (naive) vs flash SDPA backend across seq lengths.\n"
              "# Requires CUDA (flash backend is GPU-only).\n"
              "import torch, time\n"
              "import torch.nn.functional as F\n"
              "if not torch.cuda.is_available():\n"
              "    print('CUDA required for the flash backend — run this module on the 3090.')\n"
              "else:\n"
              "    from torch.nn.attention import SDPBackend, sdpa_kernel\n"
              "    B,H,D = 1,32,128\n"
              "    for S in [512, 2048, 8192]:\n"
              "        q,k,v = (torch.randn(B,H,S,D, device='cuda', dtype=torch.float16) for _ in range(3))\n"
              "        def timed(backend):\n"
              "            with sdpa_kernel(backend):\n"
              "                for _ in range(3): F.scaled_dot_product_attention(q,k,v,is_causal=True)\n"
              "                torch.cuda.synchronize(); t=time.perf_counter()\n"
              "                for _ in range(20): F.scaled_dot_product_attention(q,k,v,is_causal=True)\n"
              "                torch.cuda.synchronize(); return (time.perf_counter()-t)/20*1e3\n"
              "        try: m = timed(SDPBackend.MATH)\n"
              "        except Exception: m = float('nan')\n"
              "        fl = timed(SDPBackend.FLASH_ATTENTION)\n"
              "        print(f'seq={S:5d}  math {m:7.2f} ms  flash {fl:7.2f} ms  speedup {m/fl:5.2f}x')",
          ])

    build("05-quantization", "05_quantization.ipynb",
          viz_top=[("bitwidth", "fp16 → int8 → int4: rounding, outliers, shrinking memory, rising tok/s ceiling",
                    'viz.show("bitwidth")')],
          bench_cells=[
              "# Quantized decode vs fp16 — memory drops, ceiling rises. Needs a >=1B model + bitsandbytes\n"
              "# for a real gap (gpt2 is too small to be bandwidth-bound). Install: uv pip install -e '.[quant]'\n"
              "import torch\n"
              "from bench.harness import benchmark_generate, log_result\n"
              "from bench.models import kv_cache_generate, as_step\n"
              "try:\n"
              "    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig\n"
              "    MODEL = 'meta-llama/Llama-3.2-1B'  # or any >=1B model you have access to\n"
              "    tok = AutoTokenizer.from_pretrained(MODEL)\n"
              "    ids = tok('In the beginning, the universe was', return_tensors='pt').input_ids.to('cuda')\n"
              "    qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',\n"
              "                              bnb_4bit_compute_dtype=torch.float16)\n"
              "    m = AutoModelForCausalLM.from_pretrained(MODEL, device_map='cuda', quantization_config=qcfg).eval()\n"
              "    res = benchmark_generate(as_step(kv_cache_generate, m, ids, 64), label='quant-nf4',\n"
              "            module='05-quantization', device='cuda', dtype='nf4', model=MODEL, iters=2)\n"
              "    print(res.pretty()); log_result(res)\n"
              "except Exception as e:\n"
              "    print('Skipped live quant run (needs CUDA + bitsandbytes + model access):', e)\n"
              "    print('The visualization above still explains the mechanism end to end.')",
          ])

    build("06-attention-variants", "06_attention_variants.ipynb",
          viz_top=[("head_sharing", "MHA → GQA → MQA → MLA: shrink the KV cache (sliders wired to the real formula)",
                    'viz.show("head_sharing")')],
          bench_cells=[
              "# The KV-cache size formula — the same one the visualization above is wired to.\n"
              "from bench.models import kv_bytes\n"
              "cfg = dict(layers=32, head_dim=128, seq_len=8192, batch=8)\n"
              "gb = lambda b: b/1024**3\n"
              "mha = kv_bytes(n_kv_heads=32, **cfg)\n"
              "for name, kvh in [('MHA',32),('GQA-8',8),('MQA',1)]:\n"
              "    b = kv_bytes(n_kv_heads=kvh, **cfg)\n"
              "    print(f'{name:6s} {gb(b):6.2f} GB   {mha/b:5.1f}x smaller than MHA')\n"
              "mla = cfg['layers']*512*cfg['seq_len']*cfg['batch']*2\n"
              "print(f'{\"MLA\":6s} {gb(mla):6.2f} GB   {mha/mla:5.1f}x smaller  (latent=512)')\n"
              "# Drive the viz with any config you like:\n"
              'viz.show("head_sharing", data={"layers":32,"q_heads":32,"head_dim":128,'
              '"seq_len":8192,"batch":8,"gqa_groups":8,"mla_latent":512})',
          ])

    build("07-batching-paged-vllm", "07_batching_paged.ipynb",
          viz_top=[
              ("continuous_batching", "Static batching (idle gaps) vs continuous batching (slots always full)",
               'viz.show("continuous_batching")'),
              ("paged_attention", "PagedAttention — KV cache managed like OS virtual memory",
               'viz.show("paged_attention")'),
          ],
          bench_cells=[
              "# vLLM serving throughput scales with concurrency (continuous batching + PagedAttention).\n"
              "# Install + serve in a terminal, then run the client cell:\n"
              "#   uv pip install -e '.[serving]'\n"
              "#   uv run python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3.2-1B\n"
              "import urllib.request, json, time, concurrent.futures as cf\n"
              "BASE='http://localhost:8000'; MODEL='meta-llama/Llama-3.2-1B'\n"
              "def one():\n"
              "    body=json.dumps({'model':MODEL,'prompt':'Explain PagedAttention:','max_tokens':128,'temperature':0}).encode()\n"
              "    req=urllib.request.Request(BASE+'/v1/completions', data=body, headers={'Content-Type':'application/json'})\n"
              "    t=time.perf_counter()\n"
              "    with urllib.request.urlopen(req) as r: d=json.loads(r.read())\n"
              "    return d.get('usage',{}).get('completion_tokens',128), time.perf_counter()-t\n"
              "try:\n"
              "    for c in [1,8,32]:\n"
              "        t0=time.perf_counter()\n"
              "        with cf.ThreadPoolExecutor(max_workers=c) as ex:\n"
              "            rs=[f.result() for f in [ex.submit(one) for _ in range(c)]]\n"
              "        tot=sum(n for n,_ in rs)/(time.perf_counter()-t0)\n"
              "        print(f'concurrency {c:3d}: {tot:8.1f} total tok/s')\n"
              "except Exception as e:\n"
              "    print('Start the vLLM server first, then re-run. (', e, ')')",
          ])

    build("08-speculative-decoding", "08_speculative_decoding.ipynb",
          viz_top=[("spec_decode", "Draft proposes k tokens; target verifies in one pass; accept/reject",
                    'viz.show("spec_decode")')],
          bench_cells=[
              "# Real greedy speculative decoding: distilgpt2 (draft) + gpt2 (target).\n"
              "from bench.models import load_hf_model, speculative_generate\n"
              'draft, tok, dev = load_hf_model("distilgpt2", device="cpu")\n'
              'target, _, _ = load_hf_model("gpt2", device="cpu")\n'
              'ids = tok("In the beginning, the universe was", return_tensors="pt").input_ids\n'
              "r = speculative_generate(draft, target, tok, ids, k=4, new_tokens=48)\n"
              'print(f"mean accepted tokens / target pass: {r[\'mean_accept_per_pass\']:.2f} (k={r[\'k\']})")\n'
              'spec = {"rounds": r["rounds"], "k": r["k"], "mean_accept_per_pass": r["mean_accept_per_pass"]}\n'
              'viz.save_data("spec_decode", spec)\n'
              'viz.show("spec_decode", data=spec)',
          ])

    build("09-serving-distributed", "09_serving_distributed.ipynb",
          viz_top=[("parallelism", "Tensor vs pipeline parallelism, and prefill/decode disaggregation",
                    'viz.show("parallelism")')],
          bench_cells=[
              "# Distributed benchmarks run on Modal (A100/H100, multi-GPU). This is a template — the\n"
              "# actual run is `modal_run.py` invoked from a terminal (Modal entrypoints must be .py):\n"
              "#   uv pip install -e '.[modal]' && uv run modal setup\n"
              "#   uv run modal run 09-serving-distributed/modal_run.py --gpu A100 --tp 1\n"
              "#   uv run modal run 09-serving-distributed/modal_run.py --gpu H100 --tp 2   # tensor-parallel\n"
              "print('See 09-serving-distributed/modal_run.py — it runs vLLM on a Modal GPU tier and')\n"
              "print('logs total tok/s to results/progression.csv tagged by hardware (A100 vs H100 vs 2xH100).')",
          ])

    build("10-reasoning-inference", "10_reasoning_inference.ipynb",
          viz_top=[("test_time_scaling", "best-of-N: cost rises linearly, accuracy saturates — the compute↔quality knob",
                    'viz.show("test_time_scaling")')],
          bench_cells=[
              "# best-of-N cost curve on a real model (the shape of test-time scaling).\n"
              "from bench.models import load_hf_model, best_of_n\n"
              'model, tok, dev = load_hf_model("gpt2", device="cpu")\n'
              "ids = tok(\"Q: What is 17 + 26? Let's think step by step.\\nA:\", return_tensors='pt').input_ids\n"
              "r = best_of_n(model, tok, ids, [1,4,8,16], new_tokens=32)\n"
              "for row in r['results']: print(f\"N={row['n']:3d}  {row['total_tokens']:5d} tokens  {row['wall_s']}s\")\n"
              'viz.save_data("test_time_scaling", {"results": r["results"]})\n'
              'viz.show("test_time_scaling", data={"results": r["results"]})',
          ])

    build("capstone", "capstone.ipynb",
          viz_top=[("progression_dashboard", "The whole curriculum in one chart — tokens/sec climbing technique by technique",
                    '# renders the sample arc now; the cell below loads YOUR results/progression.csv\n'
                    'viz.show("progression_dashboard")')],
          bench_cells=[
              "# Build the dashboard from every row you logged across the modules.\n"
              "import pandas as pd, pathlib\n"
              "csv = pathlib.Path('results/progression.csv')\n"
              "if csv.exists():\n"
              "    df = pd.read_csv(csv)\n"
              "    rows = df.to_dict('records')\n"
              "    viz.save_data('progression_dashboard', {'rows': rows})\n"
              "    print(f'{len(rows)} runs logged so far')\n"
              "    display(viz.show('progression_dashboard', data={'rows': rows}))\n"
              "else:\n"
              "    print('No runs yet — work through modules 1-10 first, then re-run this cell.')",
          ],
          run_markers=["## Build the chart"],
          tail_markers=["## The narrative you should be able to give", "## Final self-check"])

    print("Done.")


if __name__ == "__main__":
    main()
