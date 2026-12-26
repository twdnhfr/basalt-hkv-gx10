"""Fresh retrieval tasks, including one whose answers require two source lookups."""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from fixtures import record_task, template, tokens
from recall import api, checked_server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--alias", default="muse-hkv-test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=729617)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=("source", "ledger"), default=["source", "ledger"])
    parser.add_argument("--tokens", type=int, default=131072)
    args = parser.parse_args()
    port = args.port
    health = checked_server(port, args.alias)

    def make(name):
        seed = args.seed + (41 if name == "source" else 73)
        text, gold = record_task(port, name, args.tokens, seed, render=False)
        rendered = template(port, text)
        assert len(tokens(port, rendered)) == args.tokens
        digest = sha256(rendered.encode()).hexdigest()
        return (name, seed, text, digest, gold)

    def test(case):
        name, seed, text, digest, gold = case
        start = time.monotonic()
        req = {
            "model": health["model"],
            "messages": [{"role": "user", "content": text}],
            "reasoning_effort": "none",
            "temperature": 0,
            "max_tokens": 1024,
        }
        result = api(port, "v1/chat/completions", req)
        seconds = time.monotonic() - start
        reply = result["choices"][0]
        answer = reply["message"].get("content") or ""
        got = re.findall(r"(?<![0-9])[0-9]{7}(?![0-9])", answer)
        usage = result["usage"]
        assert usage["prompt_tokens"] == args.tokens
        return {
            "case": name,
            "seed": seed,
            "model": health["model"],
            "parallel": args.parallel,
            "input_hash": digest,
            "usage": usage,
            "seconds": round(seconds, 3),
            "finish": reply["finish_reason"],
            "correct": sum(a == b for a, b in zip(got, gold)),
            "returned": len(got),
            "exact": gold == got,
            "got": got[:10],
            "expected": gold,
        }

    cases = list(map(make, args.cases))
    with ThreadPoolExecutor(max_workers=len(cases) if args.parallel else 1) as pool:
        for record in pool.map(test, cases):
            print(json.dumps(record), flush=True)
            with args.out.open("a") as f:
                print(json.dumps(record), file=f)


if __name__ == "__main__":
    main()
