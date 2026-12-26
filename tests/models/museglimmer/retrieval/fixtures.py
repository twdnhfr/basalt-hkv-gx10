"""Generate controlled retrieval and two-hop source lookup tasks. No user text or repository data."""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

from recall import api, checked_server, problem


def template(port, text):
    return api(
        port, "apply-template", {"messages": [{"role": "user", "content": text}], "reasoning_effort": "none"}
    )["prompt"]


def tokens(port, text):
    return api(port, "tokenize", {"content": text})["tokens"]


def record_task(port, name, n, seed, *, render=True):
    rng = random.Random(seed)
    codes = rng.sample(range(1_000_000, 10_000_000), 128)
    ids = rng.sample(range(10000, 100000), 128)
    selected = [4, 17, 38, 55, 74, 91, 107, 124]
    rng.shuffle(selected)
    if name == "source":
        # Jump from a public name to a constant in a distant file.
        aliases = rng.sample(range(10000, 100000), 128)
        order = list(range(128))
        rng.shuffle(order)
        buf = []
        for j, i in enumerate(order):
            buf.append(
                f"// modules/export_{ids[j]}.ts\nexport {{ limit_{aliases[j]} as threshold_{ids[j]} }} from './values';\n"
            )
            buf.append(f"// limits/part_{i}.ts\nexport const limit_{aliases[i]} = {codes[i]};\n")
        intro = (
            "The following excerpts are from one TypeScript project. All limit constants are re-exported by values.ts. "
            "Resolve the names below using the actual exports.\n"
        )
        question = (
            "Trace each threshold to its limit constant and return only the eight numeric values, "
            "each seven digits, separated by spaces. Order: "
            + ", ".join(f"threshold_{ids[i]}" for i in selected)
        )

        def filler(i):
            return f"// scratch/queue_{i}.ts\nexport const batch_{i} = [{rng.randrange(100, 999)}, {rng.randrange(100, 999)}];\n"
    elif name == "ledger":
        buf = [f"Record {rid}: the access code is {code}.\n" for rid, code in zip(ids, codes)]
        intro = "These records contain independent access codes.\n"
        question = (
            "Return only the eight seven-digit access codes, separated by spaces, for the following records in order: "
            + ", ".join(f"Record {ids[i]}" for i in selected)
        )

        def filler(i):
            return f"Log {i}: Station {rng.randrange(100, 999)} reported {rng.randrange(10, 99)} crates in transit.\n"
    else:
        raise ValueError(name)
    body = "".join(filler(i) for i in range(n // 10 + 64))
    filler_tokens = tokens(port, body)
    head = f"Batch {seed}.\n" + intro
    available = n - len(tokens(port, template(port, head + "".join(buf) + question))) - len(buf) * 3
    assert 0 < available < len(filler_tokens)
    # Detokenize by chunks to keep the inserted facts at line boundaries.
    lines = body.splitlines(keepends=True)
    lines = lines[: round(len(lines) * available / len(filler_tokens))]
    base_lines = len(lines)
    for j in reversed(range(len(buf))):
        lines.insert(round((j + 0.5) * base_lines / len(buf)), buf[j])
    prompt = head + "".join(lines)
    left = n - len(tokens(port, template(port, prompt + question)))
    if left < 0:
        raise ValueError(f"{name}: filler too large by {-left}")
    # More realistic padding than a long final run of one token.
    for i in range(left // 38):
        prompt += filler(100000 + i)
    left = n - len(tokens(port, template(port, prompt + question)))
    assert left >= 0
    user = prompt + " A" * left + question
    return (template(port, user) if render else user), [str(codes[i]) for i in selected]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, required=True, help="Output prefix, e.g. /tmp/bench/struct")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--alias", default="muse-hkv-test")
    parser.add_argument("--name", choices=("recall", "ledger", "source"), required=True)
    parser.add_argument("--tokens", type=int, default=131072)
    parser.add_argument("--seed", type=int, default=425)
    args = parser.parse_args()
    port, n = args.port, args.tokens
    checked_server(port, args.alias)
    seed = args.seed + n
    if args.name == "recall":
        req, _, expected = problem(port, n, seed)
        prompt = api(port, "apply-template", req)["prompt"]
    else:
        prompt, expected = record_task(port, args.name, n, seed)
    ids = tokens(port, prompt)
    assert len(ids) == n, (len(ids), n)
    # basalt-bench reads one line of comma-separated token IDs per decode fixture.
    encoded = (",".join(map(str, ids)) + "\n").encode("ascii")
    args.target.with_suffix(".ids").write_bytes(encoded)
    data = {
        "expected": expected,
        "kind": args.name,
        "seed": seed,
        "tokens": len(ids),
        "ids_sha256": sha256(encoded).hexdigest(),
        "template_hash": sha256(prompt.encode()).hexdigest(),
    }
    print(json.dumps(data))
    args.target.with_suffix(".json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
