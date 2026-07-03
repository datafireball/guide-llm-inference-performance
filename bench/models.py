"""Reusable model + generation helpers the notebooks import.

Two layers:
  * generators (naive_generate, kv_cache_generate, speculative_generate, best_of_n)
    return rich result dicts AND can be wrapped as harness step-functions.
  * exporters (export_*) turn a real model run into the small JSON snapshots the
    viz/ components consume, so visualizations step through ACTUAL data.

Kept dependency-light: torch/transformers imported lazily inside functions so
`import bench.models` never hard-fails on a machine without them.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_hf_model(name: str = "gpt2", device: str = "cpu", dtype: str = "auto"):
    """Load an HF causal LM + tokenizer. Returns (model, tokenizer, device)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    td = {"auto": (torch.float16 if device == "cuda" else torch.float32),
          "fp16": torch.float16, "fp32": torch.float32}.get(dtype, torch.float32)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=td).to(device).eval()
    return model, tok, device


# --------------------------------------------------------------------------- #
# Generators — each returns dict(new_tokens, ttft_s, ids, ...) and is timeable
# --------------------------------------------------------------------------- #
def _cuda_sync_if_needed(t) -> None:
    """Sync before reading the clock when the tensor lives on CUDA — otherwise we
    time kernel *launches*, not kernels. Costs a little pipelining; per-token
    timing is only honest with it."""
    import torch

    if t.is_cuda:
        torch.cuda.synchronize()


def naive_generate(model, prompt_ids, new_tokens: int) -> dict:
    """NAIVE: re-feed the whole growing sequence each step (use_cache=False)."""
    import torch

    with torch.no_grad():
        seq = prompt_ids.clone()
        token_times: list[float] = []
        t0 = time.perf_counter()
        ttft = 0.0
        prev = t0
        for i in range(new_tokens):
            out = model(seq, use_cache=False)
            nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
            _cuda_sync_if_needed(seq)
            now = time.perf_counter()
            if i == 0:
                ttft = now - t0
            else:
                token_times.append(now - prev)
            prev = now
    return {"ids": seq, "new_tokens": new_tokens, "ttft_s": ttft,
            "token_times_s": token_times, "n_prompt": prompt_ids.shape[1]}


def kv_cache_generate(model, prompt_ids, new_tokens: int) -> dict:
    """CACHED: prefill once, then feed only the new token each step."""
    import torch

    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(prompt_ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
        _cuda_sync_if_needed(nxt)
        ttft = time.perf_counter() - t0
        ids = [prompt_ids, nxt]
        token_times: list[float] = []
        prev = time.perf_counter()
        for _ in range(new_tokens - 1):
            out = model(nxt, past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, out.logits[:, -1, :].argmax(-1, keepdim=True)
            ids.append(nxt)
            _cuda_sync_if_needed(nxt)
            now = time.perf_counter()
            token_times.append(now - prev)
            prev = now
        seq = torch.cat(ids, dim=1)
    return {"ids": seq, "new_tokens": new_tokens, "ttft_s": ttft,
            "token_times_s": token_times, "n_prompt": prompt_ids.shape[1]}


def speculative_generate(draft, target, tok, prompt_ids, k: int = 4,
                         new_tokens: int = 96) -> dict:
    """Greedy speculative decoding. Returns per-round accept counts for the viz."""
    import torch

    with torch.no_grad():
        seq = prompt_ids.clone()
        rounds = []  # each: {proposed:[tok...], accepted:int}
        t0 = time.perf_counter()
        ttft = 0.0
        while seq.shape[1] - prompt_ids.shape[1] < new_tokens:
            draft_seq = seq
            proposed = []
            for _ in range(k):
                lo = draft(draft_seq).logits[:, -1, :].argmax(-1, keepdim=True)
                proposed.append(lo); draft_seq = torch.cat([draft_seq, lo], dim=1)
            proposed_t = torch.cat(proposed, dim=1)
            check = torch.cat([seq, proposed_t], dim=1)
            tgt = target(check).logits
            start = seq.shape[1] - 1
            tgt_next = tgt[:, start:start + k, :].argmax(-1)
            match = (tgt_next[0] == proposed_t[0])
            n_accept = 0
            for m in match:
                if m: n_accept += 1
                else: break
            accept_ids = proposed_t[:, :n_accept]
            bonus = tgt_next[:, n_accept:n_accept + 1]
            seq = torch.cat([seq, accept_ids, bonus], dim=1)
            rounds.append({
                "proposed": [tok.decode(t) for t in proposed_t[0].tolist()],
                "accepted": int(n_accept),
                "bonus": tok.decode(bonus[0].tolist()),
            })
            if ttft == 0.0:
                ttft = time.perf_counter() - t0
        wall = time.perf_counter() - t0
    total_new = seq.shape[1] - prompt_ids.shape[1]
    mean_accept = sum(r["accepted"] + 1 for r in rounds) / max(len(rounds), 1)
    return {"ids": seq, "new_tokens": total_new, "ttft_s": ttft, "wall_s": wall,
            "rounds": rounds, "k": k, "mean_accept_per_pass": mean_accept,
            "n_prompt": prompt_ids.shape[1]}


def best_of_n(model, tok, prompt_ids, n_list, new_tokens: int = 48,
              temperature: float = 0.8) -> dict:
    """Sample N candidates for each N in n_list; report cost (tokens) per N."""
    import torch

    results = []
    with torch.no_grad():
        for N in n_list:
            t0 = time.perf_counter()
            out = model.generate(
                prompt_ids.repeat(N, 1), do_sample=True, temperature=temperature,
                top_p=0.95, max_new_tokens=new_tokens, pad_token_id=tok.eos_token_id)
            wall = time.perf_counter() - t0
            texts = [tok.decode(o[prompt_ids.shape[1]:], skip_special_tokens=True) for o in out]
            results.append({"n": N, "total_tokens": N * new_tokens,
                            "wall_s": round(wall, 3), "samples": texts[:8]})
    return {"results": results, "new_tokens": new_tokens}


# --------------------------------------------------------------------------- #
# Harness bridge — wrap a generator as a step-fn for bench.harness
# --------------------------------------------------------------------------- #
def as_step(generator: Callable, model, prompt_ids, new_tokens: int):
    """Return a step-fn for benchmark_generate(). Passes per-token latencies
    through when the generator records them, unlocking ITL percentiles."""
    def step():
        r = generator(model, prompt_ids, new_tokens)
        return (r["n_prompt"], r["new_tokens"], r["ttft_s"],
                r.get("token_times_s", []))
    return step


# --------------------------------------------------------------------------- #
# KV cache math (shared by Module 6 notebook + head_sharing viz)
# --------------------------------------------------------------------------- #
def kv_bytes(layers: int, n_kv_heads: int, head_dim: int, seq_len: int,
             batch: int = 1, dtype_bytes: int = 2) -> int:
    """Bytes held in the KV cache. 2 = one each for K and V."""
    return 2 * layers * n_kv_heads * head_dim * seq_len * batch * dtype_bytes


# --------------------------------------------------------------------------- #
# Exporters — real run -> viz JSON snapshots
# --------------------------------------------------------------------------- #
def export_kv_cache_fill(tok, result: dict, model: str = "gpt2") -> dict:
    """From a kv_cache_generate/naive_generate result -> kv_cache_fill viz data."""
    ids = result["ids"][0].tolist()
    tokens = [tok.decode([i]).strip() or tok.decode([i]) for i in ids]
    return {"tokens": tokens, "n_prompt": result["n_prompt"], "model": model}


def export_attention(model_name: str = "gpt2", text: str = "The cat sat on the mat",
                     layer: int = 0, device: str = "cpu") -> dict:
    """Run a real forward pass with output_attentions and export weights for the
    QKV visualizer: tokens + attention[head][query][key] for one layer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32, attn_implementation="eager").to(device).eval()
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    attn = out.attentions[layer][0]  # [heads, q, k]
    tokens = [tok.decode([i]).replace(" ", "␣") for i in ids[0].tolist()]
    return {
        "tokens": tokens,
        "layer": layer,
        "n_heads": attn.shape[0],
        "attn": [[[round(float(a), 4) for a in row] for row in head] for head in attn],
        "model": model_name,
    }
