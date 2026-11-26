#!/usr/bin/env python3
"""8-domain exact greedy parity verifier (DFlash MTP=7 vs MTP=0).

Usage:
  1. Start server with MTP=0:   MTP=0 ./serve.sh bit325
     Save reference outputs:    python3 parity.py --save ref_parity.json
  2. Start server with MTP=7:   MTP=7 ./serve.sh bit325
     Verify exact parity:       python3 parity.py --check ref_parity.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Verify 8-domain exact greedy parity (DFlash2 vs MTP=0)")
    ap.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8100/v1"))
    ap.add_argument("--model", default=os.environ.get("SERVED_MODEL", "inkling-2-mini"))
    ap.add_argument("--max-tokens", type=int, default=256)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", help="Save MTP=0 greedy reference outputs to JSON")
    group.add_argument("--check", help="Compare live server outputs against saved MTP=0 reference JSON")
    ap.add_argument("--out-json", default="", help="Optional summary JSON output when using --check")
    args = ap.parse_args()

    bench.stream_request(args.url, args.model, "Hello.", 16, temperature=0.0)

    if args.save:
        ref = {}
        for name, prompt in bench.DOMAINS:
            r = bench.stream_request(args.url, args.model, prompt, args.max_tokens, temperature=0.0)
            ref[name] = {
                "completion_tokens": r["completion_tokens"],
                "decode_tok_s": r["decode_tok_s"],
                "text": r["text"],
            }
            print(f"  [REF] {name:10s}: {r['decode_tok_s']:7.2f} tok/s | toks={r['completion_tokens']}")
        Path(args.save).write_text(json.dumps(ref, indent=2))
        print(f"Saved reference to {args.save}")
        return

    ref = json.loads(Path(args.check).read_text())
    rows = []
    exact_count = 0
    for name, prompt in bench.DOMAINS:
        r = bench.stream_request(args.url, args.model, prompt, args.max_tokens, temperature=0.0)
        exp = ref[name]
        exact = (r["text"] == exp["text"]) and (r["completion_tokens"] == exp["completion_tokens"])
        if exact:
            exact_count += 1
        speedup = round(r["decode_tok_s"] / max(exp["decode_tok_s"], 1e-6), 2)
        rows.append({
            "domain": name,
            "exact": exact,
            "ref_tokens": exp["completion_tokens"],
            "test_tokens": r["completion_tokens"],
            "ref_tok_s": exp["decode_tok_s"],
            "test_tok_s": r["decode_tok_s"],
            "speedup": speedup,
        })
        print(
            f"  [PARITY] {name:10s}: {'EXACT' if exact else 'MISMATCH':8s} | "
            f"{r['decode_tok_s']:7.2f} vs {exp['decode_tok_s']:6.2f} tok/s ({speedup:.2f}x) | "
            f"toks={r['completion_tokens']}/{exp['completion_tokens']}"
        )

    summary = {"exact_count": exact_count, "total": len(rows), "all_exact": exact_count == len(rows), "domains": rows}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(f"PARITY SUMMARY: {exact_count}/{len(rows)} exact matches")
    if exact_count != len(rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
