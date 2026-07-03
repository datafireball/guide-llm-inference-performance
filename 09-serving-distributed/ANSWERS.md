# Module 9 — Answer Key

## Explain-it-back

**1. Tensor vs pipeline parallelism.**
TP splits *within* each layer: every matmul's weight matrix is sharded
column/row-wise across GPUs (Megatron), each GPU computes its slice of every
token, and an all-reduce stitches activations back together twice per
transformer block. That's an all-reduce every layer, every step → needs
NVLink-class interconnect, but each GPU holds 1/N of the weights and does 1/N
of the per-token work → **reduces latency** (TPOT shrinks) as well as
fitting bigger models. PP splits *across* layers: GPU0 holds layers 0–15,
GPU1 16–31; only activations at the cut cross the wire (cheap, PCIe/Ethernet
tolerable), but a single token must traverse GPUs serially — latency doesn't
drop, and pipeline *bubbles* (stages idle waiting for micro-batches) waste
step time unless you keep many micro-batches in flight. Rule: TP inside a
node for latency, PP across nodes for capacity.

**2. Why do prefill and decode interfere, and what does disaggregation ship?**
They want opposite things from the same GPU: prefill is a compute-bound burst
(a 4k-token prompt is seconds of saturated tensor cores), decode is thousands
of tiny bandwidth-bound steps that must tick every ~20 ms. Batched together,
one arriving long prefill stalls every co-resident stream's next token (ITL
spikes), and decode's matvecs waste the compute a prefill-tuned batch could
use. Disaggregation (DistServe/Splitwise) runs separate GPU pools, each
batched and provisioned for its own regime, meeting both TTFT and ITL SLOs.
The thing shipped between pools is the **KV cache** of the finished prefill —
hundreds of MB per request, streamed over NVLink/RDMA fast enough to beat
recomputing it.

**3. RadixAttention, and when prefix caching pays enormously.**
vLLM's prefix caching reuses KV blocks when a new request's prompt prefix
hash-matches a cached one. RadixAttention (SGLang) generalizes it: all live
KV lives in a radix tree keyed by token sequence, so *any* shared prefix —
not just pre-registered ones — is found, shared via block references, and
LRU-evicted. Payoff scales with shared-prefix length × request rate: a 2k
system prompt + few-shot header shared by every call turns a 2k-token
compute-bound prefill into a tree lookup (TTFT collapses ~by the prefix
fraction); agentic loops and best-of-N (Module 10), which re-send a growing
transcript every call, go from quadratic re-prefill to incremental.

**4. What does chunked prefill solve?**
Head-of-line blocking in mixed workloads. A monolithic 8k-token prefill
occupies the whole step budget for seconds, freezing every decoding stream's
ITL. Sarathi-Serve splits the prefill into chunks (say 512 tokens) and packs
each step with [one chunk + all pending decode tokens]: the long prompt
progresses while every stream keeps ticking. Bonus: decode's
bandwidth-bound matvecs piggyback on the chunk's compute-bound GEMMs, raising
utilization of both. Cost: slightly worse TTFT for the long prompt — the SLO
dial again.

**5. Pick the engine.**
- *Heavy shared prefixes* (agents, tool loops, structured output): **SGLang**
  — RadixAttention makes prefix reuse automatic and its grammar-constrained
  decoding is the fastest for JSON/schemas.
- *Long prompts + short outputs* (RAG, summarization at scale on NVIDIA):
  **TensorRT-LLM** — prefill-dominated means compute-bound, where its
  compiled kernels and FP8 shine; enable chunked prefill. (vLLM with chunked
  prefill is the flexible runner-up if you can't pay the per-model compile.)
- *CPU-only / edge / laptop*: **llama.cpp + GGUF k-quants** — designed for
  exactly that footprint; nothing GPU-centric competes off-GPU.
- Default GPU serving with broad model/feature coverage: **vLLM**.
