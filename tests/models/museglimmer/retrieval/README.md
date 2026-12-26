# Live retrieval tests

Start the local server with the alias `muse-hkv-test` as shown in the [project README](../../../../README.md).
The scripts use Python's standard library. Run them from this directory. The default port is 8080. For a different test instance, pass its `--port` and `--alias`.
All prompts are synthetic. Store the generated files outside the source tree.

```sh
out=$(mktemp -d)
python3 recall.py --tokens 32768 131072 --out "$out/recall.jsonl"
python3 holdout.py --out "$out/holdout.jsonl"
python3 followup.py --out "$out/turns.jsonl"
```

* `recall.py` places eight seven-digit codes at different depths and requests them together in a shuffled order.
  The longer sweep uses `--tokens 32768 131072 262144 524288 1048064`. Its last case can take over half an hour.
* `holdout.py` looks up eight records among 128 and resolves eight TypeScript exports through aliases in distant files.
  Use `--seed` to vary the records. The optional `--parallel` needs multiple slots for concurrent execution.
* `followup.py` asks for two codes, then requests the other six in a new message. Keep the conversation cache enabled.
  Check `usage.prompt_tokens_details.cached_tokens` to see how much of the original prompt was reused.

Compare the same seed and context length across readers. Check the exact-match flag and completion reason
alongside throughput. For cold runs, start the server with `--prompt-cache 0` and check for zero reused tokens.
The scripts record synthetic codes, timings, usage and input hashes. They do not export model reasoning.
