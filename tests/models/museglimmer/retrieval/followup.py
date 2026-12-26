"""Measure a new question about a long prefix after a previous answer."""

import argparse
import json
import re
import time
from hashlib import sha256
from pathlib import Path

from recall import api, checked_server, problem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--alias", default="muse-hkv-test")
    p.add_argument("--tokens", type=int, default=131072)
    p.add_argument("--seed", type=int, default=182013)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    port = args.port
    health = checked_server(port, args.alias)
    request, names, expected = problem(port, args.tokens, args.seed)
    content = request["messages"][0]["content"].rsplit("Return just the eight", 1)[0]
    messages = []
    for i, (keys, gold) in enumerate(((names[:2], expected[:2]), (names[2:], expected[2:]))):
        query = (
            "Return only the seven-digit access codes from the archive, separated by spaces, in the following order: "
            + ", ".join(keys)
        )
        messages.append(
            {"role": "user", "content": (content if not i else "Look back at the original records. ") + query}
        )
        req = {
            "model": health["model"],
            "messages": messages,
            "reasoning_effort": "none",
            "temperature": 0,
            "max_tokens": 768,
        }
        start = time.monotonic()
        res = api(port, "v1/chat/completions", req)
        sec = time.monotonic() - start
        usage = res["usage"]
        choice = res["choices"][0]
        text = choice["message"].get("content") or ""
        got = re.findall(r"(?<![0-9])[0-9]{7}(?![0-9])", text)
        r = {
            "model": health["model"],
            "turn": i + 1,
            "seed": args.seed,
            "input_hash": sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
            "usage": usage,
            "seconds": round(sec, 3),
            "finish": choice["finish_reason"],
            "correct": sum(a == b for a, b in zip(got, gold)),
            "expected": gold,
            "got": got[:10],
            "exact": gold == got,
        }
        print(json.dumps(r), flush=True)
        with args.out.open("a") as out:
            print(json.dumps(r), file=out)
        messages.append({"role": "assistant", "content": text})


if __name__ == "__main__":
    main()
