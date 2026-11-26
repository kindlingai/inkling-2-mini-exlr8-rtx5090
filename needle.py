#!/usr/bin/env python3
"""Long-context needle-in-a-haystack verification for Inkling-2-Mini on RTX 5090.

Usage:
  python3 needle.py [target_tokens=32000] [seed=7] [--depth 0.5]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser(description="Needle-in-a-haystack test")
    ap.add_argument("tokens", nargs="?", type=int, default=32000)
    ap.add_argument("seed", nargs="?", type=int, default=7)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8100/v1"))
    ap.add_argument("--model", default=os.environ.get("SERVED_MODEL", "inkling-2-mini"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    vocab = "alpha beta gamma delta river stone cloud paper metal glass cedar amber prism".split()
    # ~1 token per space-delimited common word in tiktoken; scale slightly so prompt lands near target
    n_words = max(200, int(args.tokens * 0.96))
    words = [rng.choice(vocab) for _ in range(n_words)]
    code = f"KX-{rng.randint(100000, 999999)}"
    pos = max(1, min(len(words) - 1, int(len(words) * args.depth)))
    words.insert(pos, f". The secret vault code is {code}. ")

    prompt = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        + " ".join(words)
        + "\n\nWhat is the secret vault code mentioned in the text above? Reply with the code only."
        + "<|end_message|><|message_model|><|content_text|>"
    )
    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": 32,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{args.url.rstrip('/')}/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.load(resp)
    dt = time.perf_counter() - t0
    ptoks = data.get("usage", {}).get("prompt_tokens", 0)
    ans = (data["choices"][0].get("text") or "").strip()
    ok = code in ans
    print(
        f"NEEDLE prompt={ptoks} depth={args.depth:.2f} time={dt:.2f}s rate={ptoks / max(dt, 1e-6):.0f} tok/s "
        f"answer={ans[:48]!r} {'PASS' if ok else 'FAIL'} (expected {code})"
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
