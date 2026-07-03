"""Capstone — nano-vllm: your engine behind a streaming HTTP API.

Everything you built, composed: the from-scratch GPT-2 (Module 7), paged KV
blocks (Module 7), continuous batching (Module 7), greedy decoding (Module
1a) — behind an endpoint that streams tokens as they decode, serving many
clients concurrently from ONE GPU loop.

    uv run python capstone/nano_vllm_server.py            # starts :8321
    curl -N -X POST localhost:8321/generate \
         -d '{"prompt": "The RTX 3090 is", "max_tokens": 40}'
    uv run python capstone/load_test.py                   # the exam

Architecture (one screen, on purpose):
    HTTP threads ──submit──▶ ContinuousBatcher.waiting
                              │  engine thread: step() forever
                              ▼
    HTTP threads ◀─poll──── Request.output_ids grows each step
"""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "07-batching-paged-vllm"))

PORT = 8321


class Engine:
    """Owns the GPU. One thread steps the batcher; HTTP threads just submit
    and watch their request object fill up."""

    def __init__(self, model_name: str = "gpt2", max_batch: int = 16):
        import torch
        from transformers import AutoTokenizer
        from toy_engine import ContinuousBatcher, MinimalGPT2

        assert torch.cuda.is_available(), "nano-vllm needs the GPU"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        model = MinimalGPT2.from_hf(model_name, device="cuda")
        self.batcher = ContinuousBatcher(model, n_kv_blocks=2048,
                                         max_batch=max_batch)
        self._req_id = 0
        self._lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            if self.batcher.waiting or self.batcher.running:
                with self._lock:
                    self.batcher.step()
            else:
                time.sleep(0.002)

    def submit(self, prompt: str, max_tokens: int):
        from toy_engine import Request

        ids = self.tok(prompt, return_tensors="pt").input_ids[0][:512]
        with self._lock:
            self._req_id += 1
            req = Request(self._req_id, ids, max_new_tokens=max_tokens)
            self.batcher.submit(req)
        return req


ENGINE: Engine | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def do_POST(self):
        if self.path != "/generate":
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        req = ENGINE.submit(body.get("prompt", ""),
                            int(body.get("max_tokens", 64)))
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        sent = 0
        t0 = time.perf_counter()
        while True:
            n = len(req.output_ids)
            if n > sent:
                text = ENGINE.tok.decode(req.output_ids[sent:n])
                data = text.encode()
                self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
                sent = n
            if req.done or time.perf_counter() - t0 > 120:
                break
            time.sleep(0.005)
        self.wfile.write(b"0\r\n\r\n")


def main() -> None:
    global ENGINE
    print("loading model + engine ...")
    ENGINE = Engine()
    print(f"nano-vllm serving on http://localhost:{PORT}/generate")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
