"""Module 5 — weight quantization: fp16 vs int8 (LLM.int8) vs nf4 (QLoRA).

The honest story this benchmark tells: at batch 1 on a small-ish model,
quantization reliably wins MEMORY but does not always win SPEED — bnb's
int8/nf4 matmuls pay dequant overhead that can exceed the bandwidth saved.
The speed win arrives when the model is big enough to be truly
bandwidth-bound (or with kernels like Marlin/AWQ built for speed). Watch
peak_mem_mb fall and tok/s move — in whichever direction it moves.

Needs: uv pip install bitsandbytes
    uv run python 05-quantization/bench.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench import benchmark_generate, log_result  # noqa: E402
from bench.models import kv_cache_generate, as_step  # noqa: E402

PROMPT = "The key ideas that make large language model inference fast are"


def load(model_name: str, quant: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    kw = {"dtype": torch.float16}
    if quant == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="cuda", **kw).eval()
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B",
                    help="falls back to gpt2-large if gated/unavailable")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    import torch

    model_name = args.model
    try:
        from huggingface_hub import auth_check
        auth_check(model_name)
    except Exception:
        print(f"({model_name} not accessible -> falling back to gpt2-large)\n")
        model_name = "gpt2-large"

    for quant in ("fp16", "int8", "nf4"):
        try:
            model, tok = load(model_name, quant)
        except Exception as e:  # bitsandbytes missing, OOM, ...
            print(f"[skip {quant}] {type(e).__name__}: {e}")
            continue
        prompt_ids = tok(PROMPT, return_tensors="pt").input_ids.to("cuda")
        res = benchmark_generate(
            as_step(kv_cache_generate, model, prompt_ids, args.tokens),
            label=f"quant-{quant}", module="05-quantization",
            warmup=1, iters=args.iters, device="cuda", dtype=quant,
            model=model_name, notes="bnb weight-only quant, kv-cache decode",
        )
        print(res.pretty()); print(f"logged -> {log_result(res)}\n")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
