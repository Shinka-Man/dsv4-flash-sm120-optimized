#!/usr/bin/env python3
"""DSv4-Flash benchmark suite (Lna-Lab).

Usage examples:
    python3 bench_dsv4.py --mode burst --concurrency 1 4 8 16
    python3 bench_dsv4.py --mode steady --workers 16 --total-s 60
"""
import argparse
import concurrent.futures as cf
import json
import statistics as st
import sys
import time
import urllib.request

ENDPOINT_DEFAULT = "http://localhost:9000/v1/chat/completions"
PROMPT = (
    "You are a token generator. Output exactly the digits 0 through 9 "
    "repeating, separated by spaces, until you are stopped. Begin: "
    "0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7"
)


def one_request(endpoint, max_tokens, idx):
    body = json.dumps({
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
        "seed": idx,
    }).encode()
    req = urllib.request.Request(
        endpoint, data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        payload = json.loads(r.read())
    elapsed = time.perf_counter() - t0
    n = payload.get("usage", {}).get("completion_tokens", 0)
    return {"elapsed": elapsed, "tokens": n, "tps": n / elapsed if n else 0.0}


def burst(endpoint, levels, max_tokens):
    for c in levels:
        print(f"\n=== burst concurrency={c} max_tokens={max_tokens} ===")
        results = []
        wall0 = time.perf_counter()
        with cf.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [ex.submit(one_request, endpoint, max_tokens, i)
                    for i in range(c)]
            for f in cf.as_completed(futs):
                try:
                    results.append(f.result())
                except Exception as e:
                    print(f"  err: {e}", file=sys.stderr)
        wall = time.perf_counter() - wall0
        if not results:
            continue
        total = sum(r["tokens"] for r in results)
        per = [r["tps"] for r in results]
        print(f"  reqs:{len(results)} tokens:{total} wall:{wall:.2f}s")
        print(f"  AGGREGATE tps:   {total / wall:.2f}")
        print(f"  per-req median:  {st.median(per):.2f}")
        print(f"  per-req min/max: {min(per):.2f} / {max(per):.2f}")


def steady_worker(endpoint, wid, max_tokens, deadline, out):
    idx = wid * 100000
    while time.perf_counter() < deadline:
        try:
            out.append(one_request(endpoint, max_tokens, idx)["tokens"])
        except Exception:
            out.append(-1)
        idx += 1


def steady(endpoint, workers_n, max_tokens, warmup_s, total_s):
    print(f"\n=== steady workers={workers_n} max_tokens={max_tokens} "
          f"warmup={warmup_s}s measure={total_s}s ===")
    wr = []
    dl_w = time.perf_counter() + warmup_s
    with cf.ThreadPoolExecutor(max_workers=workers_n) as ex:
        for i in range(workers_n):
            ex.submit(steady_worker, endpoint, i, max_tokens, dl_w, wr)
    print(f"  warmup: {len(wr)} reqs in ~{warmup_s}s")
    out = []
    t0 = time.perf_counter()
    dl = t0 + total_s
    with cf.ThreadPoolExecutor(max_workers=workers_n) as ex:
        for i in range(workers_n):
            ex.submit(steady_worker, endpoint, i, max_tokens, dl, out)
    el = time.perf_counter() - t0
    ok = [r for r in out if r > 0]
    err = [r for r in out if r <= 0]
    tok = sum(ok)
    print(f"  reqs:{len(ok)} (errors:{len(err)}) tokens:{tok} wall:{el:.2f}s")
    print(f"  STEADY-STATE: {tok / el:.2f} tok/s aggregate")
    print(f"  reqs/sec:     {len(ok) / el:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default=ENDPOINT_DEFAULT)
    p.add_argument("--mode", choices=["burst", "steady"], default="burst")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--total-s", type=float, default=60.0)
    p.add_argument("--warmup-s", type=float, default=15.0)
    args = p.parse_args()
    if args.mode == "burst":
        burst(args.endpoint, args.concurrency, args.max_tokens)
    else:
        steady(args.endpoint, args.workers, args.max_tokens,
               args.warmup_s, args.total_s)
