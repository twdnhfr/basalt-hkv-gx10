"""Reproducible, shuffled archive retrieval for a local Basalt test server.

All prompts are synthetic. Store only metrics, hashes and the eight short answers.
"""

import argparse
import hashlib
import itertools
import json
import random
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

KEYS = [
    "silver-falcon",
    "crimson-prism",
    "emerald-voyager",
    "golden-summit",
    "frost-canyon",
    "shadow-comet",
    "crystal-nexus",
    "obsidian-monolith",
]


def api(port, route, payload=None):
    req = Request(
        f"http://127.0.0.1:{port}/{route}",
        None if payload is None else json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=36000) as response:
        return json.load(response)


def checked_server(port, alias):
    health = api(port, "health")
    if health.get("status") != "ok" or health.get("model") != alias or not health.get("loaded"):
        raise SystemExit(f"Start the test model {alias!r} on port {port} and wait for it to load")
    return health


def problem(port, target, seed):
    rng = random.Random(seed)
    keys = KEYS.copy()
    codes = dict(zip(keys, rng.sample(range(1000000, 10000000), len(keys))))
    rng.shuffle(keys)
    instruction = (
        "Return just the eight 7-digit access codes, separated by spaces, in the following order: "
        + ", ".join(keys)
    )

    def chat(text):
        return {
            "messages": [{"role": "user", "content": text}],
            "reasoning_effort": "none",
            "temperature": 0,
            "max_tokens": 448,
        }

    def count(text):
        return len(api(port, "tokenize", {"content": text})["tokens"])

    header = f"Ledger {seed}, archive length group {target}.\n"
    body = "".join(
        f"Log {i}: Station {rng.randrange(100, 999)} reported {rng.randrange(10, 99)} crates in transit.\n"
        for i in range(target // 12 + 30)
    )
    tokens = api(port, "tokenize", {"content": body})["tokens"]
    inserts = [f"\nArchive record: The access code for {key} is {codes[key]}.\n" for key in KEYS]
    n = (
        target
        - count(api(port, "apply-template", chat(header + "".join(inserts) + instruction))["prompt"])
        - 32
    )
    assert 0 < n <= len(tokens)
    offsets = [0] + [round(n * (0.05 + i * 0.90 / 7)) for i in range(8)] + [n]
    parts = []
    for i, (start, end) in enumerate(itertools.pairwise(offsets)):
        parts.append(api(port, "detokenize", {"tokens": tokens[start:end]})["content"])
        if i < 8:
            parts.append(inserts[i])
    prefix = header + "".join(parts) + "\n"

    def size(data):
        return count(api(port, "apply-template", data)["prompt"])

    raw = chat(prefix + instruction)
    extra = target - size(raw)
    if extra < 0:
        raise ValueError(f"prompt too long: {-extra}")
    req = chat(prefix + " A" * extra + instruction)
    assert size(req) == target
    return req, keys, [str(codes[k]) for k in keys]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--alias", default="muse-hkv-test")
    parser.add_argument("--seed", type=int, default=425)
    parser.add_argument("--tokens", nargs="+", type=int, default=[131072])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    port = args.port
    health = checked_server(port, args.alias)
    for n in args.tokens:
        seed = args.seed + n
        print("preparing", n, seed, flush=True)
        req, keys, expected = problem(port, n, seed)
        prompt_hash = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
        req["model"] = health["model"]
        print("running", n, prompt_hash, flush=True)
        start = time.monotonic()
        result = api(port, "v1/chat/completions", req)
        elapsed = time.monotonic() - start
        choice = result["choices"][0]
        got = re.findall(r"(?<!\d)\d{7}(?!\d)", choice["message"].get("content") or "")
        usage = result["usage"]
        r = {
            "model": health["model"],
            "target": n,
            "seed": seed,
            "input_hash": prompt_hash,
            "usage": usage,
            "seconds": round(elapsed, 3),
            "finish": choice["finish_reason"],
            "returned": len(got),
            "correct": sum(x == y for x, y in zip(expected, got)),
            "exact": expected == got,
            "keys": keys,
            "expected": expected,
            "got": got,
        }
        metrics = api(port, "metrics")
        r["last"] = next(
            (
                {k: v for k, v in row.items() if isinstance(v, (int, float))}
                for row in metrics["requests"]
                if row["prompt_tokens"] == n and row["output_tokens"] == usage["completion_tokens"]
            ),
            {},
        )
        print(json.dumps(r), flush=True)
        with args.out.open("a", encoding="utf-8") as f:
            print(json.dumps(r), file=f)
        assert usage["prompt_tokens"] == n, usage


if __name__ == "__main__":
    main()
