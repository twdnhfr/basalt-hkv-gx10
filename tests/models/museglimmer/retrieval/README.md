# Reproduce a retrieval test

Use Python 3.12 or later and run these commands from the **repository root**. The scripts use the
standard library. Inputs are synthetic. Keep generated files outside the source tree.

Start the [example server](../../../../README.md#build-and-run) in a second terminal. Its alias is
`muse-hkv-test` and its port is 8080. Override both with `--alias` and `--port` if needed.
For fresh requests add `--prompt-cache 0` to the server command. Make requests one at a time.

```sh
cases=tests/models/museglimmer/retrieval
out=$(mktemp -d)
python3 "$cases/recall.py" --tokens 32768 131072 --out "$out/recall.jsonl"
python3 "$cases/holdout.py" --out "$out/holdout.jsonl"
```

* `recall.py` places eight seven-digit codes at different depths and requests them together in a shuffled order.
  The longer sweep uses `--tokens 32768 131072 262144 524288 1048064`. Its last case can take over half an hour.
* `holdout.py` looks up eight records among 128 and resolves eight TypeScript exports through aliases in distant files.
  Use `--seed` to vary the records. The optional `--parallel` needs multiple slots for concurrent execution.

Compare the same seed, model, input hash and context length across readers. Check `exact`, `finish` and
`usage.prompt_tokens_details.cached_tokens` alongside throughput. A cold request should reuse zero tokens.
The recall hash covers the sorted JSON request before the model alias is added. The holdout hash covers
the rendered prompt. The scripts store synthetic codes, timings, usage and input hashes. They omit model reasoning.

## Export the same input for both engines

The server provides its own tokenizer and chat template. This step exports one line of comma-separated
IDs for the `struct` slot of `basalt-bench`. The output is a synthetic recall prompt, distinct from the
built-in `struct` prompt.

```sh
python3 "$cases/fixtures.py" --name recall --tokens 131072 --seed 425 --target "$out/struct"
```

The GX10 run used SHA-256 `72e6031b4ec5638c51d64147a6141df91bc137b51c4543e006144bdf56af705e`
for `struct.ids`, including its final newline. The matching tokenizer and template are required to reproduce
that digest. If they differ, generate one fixture and share that same file between the two engines.

Stop the example server. Build [Basalt v0.10.0](https://github.com/jesdga95/basalt/tree/v0.10.0)
separately with the same compiler, build type, architecture and model selection. Set `BASELINE` to that
checkout's root and `MODEL` to the same pack used above. Run all four steps in one terminal.

```sh
for run in A1 B1 B2 A2
do
  case "$run" in
    A*) app="$BASELINE/bin"; kv=fp16 ;;
    B*) app="$PWD/bin"; kv=hkv ;;
  esac
  mkdir "$out/$run" || break
  "$app/basalt-bench" --engine "$app/basalt" --model "$MODEL" --gpu 0 --kv "$kv" \
    --spec 16 --seed 1 -t struct --fixtures "$out" --reproducible -o json \
    --logs "$out/$run" > "$out/$run/result.json" || break
done
```

Check `engine_info.kv`, the reported revision, token count, `ms_per_window` and `passes_per_s` in each
result. Record the power limit and thermal conditions when available. Raw logs may contain local paths.

## Test a follow-up

Restart the example server with the conversation cache enabled by omitting `--prompt-cache 0`.
The first request asks for two codes. The next asks for the other six without repeating the answers.

```sh
python3 "$cases/followup.py" --tokens 131072 --out "$out/turns.jsonl"
```

Check how many tokens the second request reused. This measures a cached conversation. The
[GX10 results](../../../../docs/benchmarks/muse-hkv.md) report these separately from cold requests.
