"""Trust gates for the toy engine, in dependency order:

1. MinimalGPT2 must match transformers' GPT-2 logits (else nothing means anything)
2. paged decode must produce the SAME tokens as contiguous decode
3. the allocator must actually recycle blocks (else 'continuous' is a lie)

Run:  uv run pytest 07-batching-paged-vllm/test_toy_engine.py -q
(needs CUDA; skips cleanly without it)
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def engine_parts():
    from toy_engine import MinimalGPT2

    model = MinimalGPT2.from_hf("gpt2", device="cuda", dtype=torch.float16)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    return model, tok


@cuda
def test_minimal_gpt2_matches_hf(engine_parts):
    from transformers import GPT2LMHeadModel

    model, tok = engine_parts
    hf = GPT2LMHeadModel.from_pretrained("gpt2").to("cuda", torch.float16).eval()
    ids = tok("Paged attention treats the KV cache", return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        ours = model(ids)
        ref = hf(ids).logits
    # fp16 accumulation differs slightly between implementations; what must
    # agree is the RANKING (greedy decode), plus close values
    assert torch.equal(ours.argmax(-1), ref.argmax(-1)), "greedy tokens diverge from HF"
    assert (ours - ref).abs().max().item() < 0.5


@cuda
def test_paged_decode_matches_contiguous(engine_parts):
    """Greedy generation through block tables must equal plain generation."""
    from toy_engine import ContinuousBatcher, Request

    model, tok = engine_parts
    prompt = tok("The operating system analogy for the KV cache",
                 return_tensors="pt").input_ids[0]
    n_new = 24

    # reference: contiguous greedy decode via full re-forward (slow, simple, right)
    seq = prompt[None].to("cuda")
    with torch.no_grad():
        for _ in range(n_new):
            nxt = model(seq)[0, -1].argmax()
            seq = torch.cat([seq, nxt.view(1, 1)], dim=1)
    ref_tokens = seq[0, len(prompt):].tolist()

    engine = ContinuousBatcher(model, n_kv_blocks=64, block_size=16, max_batch=4)
    req = Request(0, prompt, max_new_tokens=n_new)
    engine.run([req])
    assert req.output_ids == ref_tokens, (
        "paged decode diverged from contiguous decode — block table or "
        "position bookkeeping is wrong")


@cuda
def test_blocks_are_recycled(engine_parts):
    from toy_engine import ContinuousBatcher, Request

    model, tok = engine_parts
    engine = ContinuousBatcher(model, n_kv_blocks=64, block_size=16, max_batch=4)
    free0 = engine.paged.n_free_blocks
    prompts = ["First request.", "Second, rather longer request about paging.",
               "Third request.", "Fourth and final request in the batch."]
    reqs = [Request(i, tok(p, return_tensors="pt").input_ids[0], 20)
            for i, p in enumerate(prompts)]
    engine.run(reqs)
    assert engine.paged.n_free_blocks == free0, "blocks leaked"
    assert all(len(r.output_ids) == 20 for r in reqs)
