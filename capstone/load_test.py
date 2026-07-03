"""Capstone exam: hammer nano-vllm with concurrent clients and report SLOs.

    uv run python capstone/nano_vllm_server.py     # terminal 1
    uv run python capstone/load_test.py            # terminal 2

Targets to beat on the 3090 (see capstone/README.md):
    total throughput  >= 150 tok/s at 16 concurrent clients
    TTFT p99          <= 2000 ms
    every stream non-empty, no errors
"""
from __future__ import annotations

import concurrent.futures as cf
import http.client
import json
import time

HOST, PORT = "localhost", 8321
N_CLIENTS = 16
MAX_TOKENS = 64


def one_client(i: int) -> dict:
    conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
    body = json.dumps({"prompt": f"Request {i}: the key to fast inference is",
                       "max_tokens": MAX_TOKENS})
    t0 = time.perf_counter()
    conn.request("POST", "/generate", body)
    resp = conn.getresponse()
    ttft = None
    chunks = []
    while True:
        # read1 returns as soon as ONE chunk arrives; read(n) would block
        # until n bytes accumulate and corrupt the TTFT measurement
        chunk = resp.read1(4096)
        if not chunk:
            break
        if ttft is None:
            ttft = time.perf_counter() - t0
        chunks.append(chunk)
    return {"ttft_s": ttft or -1, "wall_s": time.perf_counter() - t0,
            "n_bytes": sum(len(c) for c in chunks)}


def main() -> None:
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(N_CLIENTS) as ex:
        results = list(ex.map(one_client, range(N_CLIENTS)))
    wall = time.perf_counter() - t0

    ttfts = sorted(r["ttft_s"] * 1000 for r in results)
    total_tokens = N_CLIENTS * MAX_TOKENS
    print(f"{N_CLIENTS} concurrent clients x {MAX_TOKENS} tokens, "
          f"wall {wall:.2f}s")
    print(f"  total throughput : {total_tokens / wall:7.1f} tok/s "
          f"(target >= 150)")
    print(f"  TTFT p50 / p99   : {ttfts[len(ttfts) // 2]:.0f} / "
          f"{ttfts[-1]:.0f} ms (p99 target <= 2000)")
    empty = [r for r in results if r['n_bytes'] == 0]
    print(f"  empty streams    : {len(empty)} (target 0)")
    ok = (total_tokens / wall >= 150 and ttfts[-1] <= 2000 and not empty)
    print(f"\n{'PASS — write your perf report' if ok else 'NOT YET'}")


if __name__ == "__main__":
    main()
