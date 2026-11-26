#!/usr/bin/env python3
"""Standalone RTX 5090 benchmark script for Inkling-2-Mini EXLR8 + DFlash.

Zero third-party dependencies (Python 3 stdlib only).

Usage:
  python3 bench.py smoke
  python3 bench.py domains [--max-tokens 256]
  python3 bench.py concurrent [--streams 1,2,4,6] [--max-tokens 256] [--think] [--temp 0.0]
  python3 bench.py prefill [--lengths 4096,8192,32768,65536,131072]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.request

DOMAINS: list[tuple[str, str]] = [
    (
        "Code",
        "Write a complete, production-quality Python implementation of a thread-safe LRU cache with TTL expiration, "
        "doubly-linked list O(1) eviction, statistics tracking, and comprehensive docstrings. Output only code.",
    ),
    (
        "Math",
        "Derive step by step the closed-form solution of the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} + 2^n "
        "with a_0 = 1, a_1 = 4. Show the characteristic equation, particular solution, initial conditions, and verify for n=0,1,2,3,4.",
    ),
    (
        "JSON",
        "Generate a valid JSON object representing a cloud infrastructure inventory with 8 microservices. "
        "Each service must include id, name, language, version, replicas, cpu_millicores, memory_mb, ports, "
        "env_vars, healthcheck_path, and dependencies. Output strictly valid JSON only.",
    ),
    (
        "HTML",
        "Write a complete single-file responsive HTML5 page with embedded CSS for a modern developer analytics dashboard "
        "featuring a sidebar navigation, 4 KPI metric cards, a styled data table with 6 rows, and a clean dark theme.",
    ),
    (
        "Prose",
        "Write a clear, well-structured technical essay explaining how Raft consensus achieves leader election, "
        "log replication, and safety across network partitions compared to Paxos.",
    ),
    (
        "Narrative",
        "Write a vivid short story set in a misty Pacific Northwest lighthouse during an autumn storm, "
        "following an engineer repairing the Fresnel lens mechanism before a freighter rounds the headland.",
    ),
    (
        "Summary",
        "Provide a structured executive summary with key takeaways, architectural trade-offs, and deployment recommendations "
        "for migrating a monolithic e-commerce platform serving 50,000 requests per second to an event-driven architecture "
        "with Kafka, PostgreSQL read replicas, Redis caching, and zero-downtime blue-green rollouts.",
    ),
    (
        "Counting",
        "Count sequentially from 1 to 250, printing each number followed by a comma and a space on a single continuous line. "
        "Do not skip any numbers and do not add commentary.",
    ),
]

PROSE_PROMPTS = [
    "Write a clear, well-structured technical essay explaining how Raft consensus achieves leader election, log replication, and safety across network partitions compared to Paxos.",
    "Explain the architectural trade-offs between LSM-trees and B+ trees for write-heavy time-series databases, covering compaction amplification, bloom filters, and range scans.",
    "Discuss how modern out-of-order superscalar CPUs avoid pipeline hazards using Tomasulo's algorithm, reorder buffers, speculative execution, and memory disambiguation.",
    "Write an in-depth analysis of why HTTP/3 replaced TCP with QUIC, detailing head-of-line blocking, 0-RTT handshakes, connection migration, and congestion control.",
    "Describe the evolution of GPU warp scheduling and tensor core memory hierarchies from Volta through Blackwell, focusing on register pressure, shared memory bank conflicts, and async copies.",
    "Provide a thorough overview of garbage collection strategies in managed runtimes, comparing generational copying collectors, tri-color concurrent mark-sweep, and ZGC colored pointers.",
]


def make_token_prompt(length: int, seed: int) -> list[int]:
    x = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    out = []
    for _ in range(length):
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.append(500 + int((x >> 32) % 25000))
    return out


def stream_request(
    base_url: str,
    model: str,
    prompt,
    max_tokens: int,
    temperature: float = 0.0,
    think: bool = False,
    raw_tokens: bool = False,
) -> dict:
    if raw_tokens:
        url = f"{base_url.rstrip('/')}/completions"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        is_chat = False
    elif think:
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": "high",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        is_chat = True
    else:
        url = f"{base_url.rstrip('/')}/completions"
        formatted = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>" + prompt + "<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        payload = {
            "model": model,
            "prompt": formatted,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        is_chat = False

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    chunks = 0
    parts = []
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                if is_chat:
                    delta = ch[0].get("delta") or {}
                    txt = (
                        (delta.get("content") or "")
                        + (delta.get("reasoning_content") or "")
                        + (delta.get("reasoning") or "")
                    )
                else:
                    txt = ch[0].get("text") or ""
                if txt:
                    chunks += 1
                    parts.append(txt)
                    if t_first is None:
                        t_first = time.perf_counter()
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    ptoks = (usage or {}).get("prompt_tokens", 0)
    ctoks = (usage or {}).get("completion_tokens", chunks)
    return {
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(t_end - t0, 4),
        "prefill_tok_s": round(ptoks / max(ttft, 1e-6), 1) if ptoks else 0.0,
        "decode_tok_s": round(max(ctoks - 1, 1) / gen_s, 2) if ctoks > 1 else 0.0,
        "text": "".join(parts),
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark Inkling-2-Mini on RTX 5090")
    ap.add_argument("mode", choices=["smoke", "domains", "concurrent", "prefill"])
    ap.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8100/v1"))
    ap.add_argument("--model", default=os.environ.get("SERVED_MODEL", "inkling-2-mini"))
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--streams", default="1,2,4,6")
    ap.add_argument("--lengths", default="4096,8192,32768,65536,131072")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    result = {"mode": args.mode, "url": args.url, "model": args.model}

    if args.mode == "smoke":
        r = stream_request(args.url, args.model, "What is 17 * 23? Reply with the number only.", 32, temperature=0.0)
        ok = "391" in r["text"]
        print(f"SMOKE {'PASS' if ok else 'FAIL'} | answer={r['text'].strip()[:60]!r} | ttft={r['ttft_s']}s | {r['decode_tok_s']} tok/s")
        result["smoke"] = {**r, "pass": ok}
        if not ok:
            raise SystemExit(1)

    elif args.mode == "domains":
        stream_request(args.url, args.model, "Hello.", 16, temperature=0.0)
        rows = {}
        for name, prompt in DOMAINS:
            r = stream_request(args.url, args.model, prompt, args.max_tokens, temperature=args.temp, think=args.think)
            rows[name] = {k: v for k, v in r.items() if k != "text"}
            print(f"  {name:10s}: {r['decode_tok_s']:7.2f} tok/s | toks={r['completion_tokens']:4d} | ttft={r['ttft_s']:.3f}s")
        result["domains"] = rows

    elif args.mode == "concurrent":
        stream_request(args.url, args.model, "Hello.", 16, temperature=0.0)
        sweeps = {}
        for c in [int(x) for x in args.streams.split(",") if x.strip()]:
            prompts = [PROSE_PROMPTS[i % len(PROSE_PROMPTS)] for i in range(c)] if args.think else [DOMAINS[i % len(DOMAINS)][1] for i in range(c)]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                futs = [ex.submit(stream_request, args.url, args.model, p, args.max_tokens, args.temp, args.think) for p in prompts]
                rs = [f.result() for f in futs]
            wall = time.perf_counter() - t0
            tot = sum(r["completion_tokens"] for r in rs)
            agg_dec = sum(max(r["completion_tokens"] - 1, 1) for r in rs) / max(max(r["gen_s"] for r in rs), 1e-6)
            per_user = sum(r["decode_tok_s"] for r in rs) / c
            sweeps[f"c{c}"] = {
                "c": c,
                "agg_decode_tok_s": round(agg_dec, 2),
                "agg_e2e_tok_s": round(tot / max(wall, 1e-6), 2),
                "per_user_tok_s": round(per_user, 2),
                "total_tokens": tot,
                "wall_s": round(wall, 3),
                "ttft_s": [r["ttft_s"] for r in rs],
            }
            print(f"  C={c}: agg_decode={agg_dec:7.2f} tok/s | per_user={per_user:6.2f} tok/s | wall={wall:.2f}s | toks={tot}")
        result["concurrent"] = sweeps

    elif args.mode == "prefill":
        stream_request(args.url, args.model, make_token_prompt(256, args.seed - 1), 1, raw_tokens=True)
        rows = {}
        for i, L in enumerate(int(x) for x in args.lengths.split(",") if x.strip()):
            r = stream_request(args.url, args.model, make_token_prompt(L, args.seed + i * 17), 1, raw_tokens=True)
            rows[str(L)] = {k: v for k, v in r.items() if k != "text"}
            print(f"  PF L={L:6d}: {r['prefill_tok_s']:8.1f} tok/s | ttft={r['ttft_s']:.3f}s | ptoks={r['prompt_tokens']}")
        result["prefill"] = rows

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
