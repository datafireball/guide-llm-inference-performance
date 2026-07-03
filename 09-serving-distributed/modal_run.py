"""Module 9 — run a vLLM server on a Modal GPU tier and benchmark it.

Demonstrates reproducible benchmarking across hardware (A100 / H100 / L4) and tensor
parallelism, using external hardware providers as the curriculum calls for. Same
vLLM engine as Module 7, but on rented big GPUs with multi-GPU tensor parallel.

    uv pip install -e ".[modal]"
    uv run modal setup                    # workspace: binwang-cu
    uv run modal run 09-serving-distributed/modal_run.py --gpu A100 --tp 1
    uv run modal run 09-serving-distributed/modal_run.py --gpu H100 --tp 2

Notes
-----
* This is a template: adjust the model, GPU count, and vLLM args to your run.
* It benchmarks IN-PROCESS (offline vLLM LLM engine) for simplicity — no HTTP server
  needed — measuring total tok/s at a target batch size. For online serving, launch
  vllm.entrypoints.openai.api_server as a Modal web endpoint and reuse M7's client.
"""

from __future__ import annotations

import modal

app = modal.App("inference-perf-m9")

# vLLM + deps baked into the image so the container starts fast.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "huggingface_hub")
)


@app.function(image=image, gpu="A100", timeout=1800)
def bench_vllm(model: str, tp: int, batch: int, max_tokens: int, gpu: str):
    """Runs offline vLLM generation and returns total tokens/sec."""
    import time
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, tensor_parallel_size=tp, dtype="float16",
              gpu_memory_utilization=0.9, enforce_eager=False)
    prompts = ["Explain how PagedAttention improves LLM serving throughput."] * batch
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0)

    llm.generate(prompts[:1], sp)  # warmup
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    wall = time.perf_counter() - t0

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    total_tok_s = total_tokens / wall
    print(f"[{gpu} tp={tp} batch={batch}] {total_tok_s:.1f} total tok/s "
          f"({total_tokens} tokens in {wall:.2f}s)")
    return {"gpu": gpu, "tp": tp, "batch": batch,
            "total_tok_s": round(total_tok_s, 2), "total_tokens": total_tokens}


@app.local_entrypoint()
def main(model: str = "meta-llama/Llama-3.1-8B-Instruct",
         gpu: str = "A100", tp: int = 1, batch: int = 32, max_tokens: int = 128):
    # Re-map the function's GPU request per invocation.
    fn = bench_vllm.with_options(gpu=f"{gpu}:{tp}" if tp > 1 else gpu)
    result = fn.remote(model=model, tp=tp, batch=batch, max_tokens=max_tokens, gpu=gpu)
    print("Result:", result)

    # Log to the shared CSV locally so it joins the progression chart.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bench import BenchResult, log_result
    log_result(BenchResult(
        module="09-serving-distributed", label=f"vllm-{gpu}-tp{tp}-b{batch}",
        throughput_tok_s=0.0, ttft_ms=0.0, tpot_ms=0.0,
        total_tok_s=result["total_tok_s"], new_tokens=max_tokens, batch_size=batch,
        device="cuda", dtype="fp16", model=model, hardware=f"Modal {gpu} x{tp}",
        notes="offline vLLM on Modal; tensor-parallel; total_tok_s headline",
    ))
    print("Logged to results/progression.csv")
