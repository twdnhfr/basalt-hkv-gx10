# Basalt HKV

Basalt HKV is an experimental C++ and CUDA port of
[HorizonKV](https://github.com/ashhart/HKV/tree/v0.9.0) (`v0.9.0`)
for **Muse Glimmer 1.5** on a single NVIDIA Blackwell GPU. It builds on
[Basalt 0.12.0](https://github.com/jesdga95/basalt/tree/v0.12.0) (including LoRA adapter support).

For long prompts, the decoder reads selected pages of the key/value cache on each step. The RAM
readers keep the entire archive in memory. The NVMe and streaming readers move older pages to a
temporary file, optionally quantized to INT8 or HKV v0.9.0 mean-centered WHT-4 (4-bit), and reuse
archived pages across questions. The `*-res` and `hkv-stream-wht4` modes add HKV v0.9.0
**Zero-Drop Value Moment Residuals** (Theorem 1 Box∩Ball bounds + Tensor-Core pruned-page mass
compensation) so pruned pages contribute their exact mean-key/mean-value moment back into softmax.
**Page selection and optional INT8/WHT-4 storage are lossy.**

[Build and run](#build-and-run) · [GX10 results](docs/benchmarks/muse-hkv.md) ·
[Architecture](docs/architecture/muse-hkv.md) · [Tests](#check-the-port) · [Upstream README](README.basalt.md)

## What changed on the GX10

The results below cover the original readers in `hkv-v0.1.0-rc.1`. At 1,048,064 input tokens,
`hkv-nvme` released **12.49 GiB** of mapped KV memory after ingest.
The first token still took almost 34 minutes. For short answers to a fresh million-token prompt, reading
the prompt accounts for most of the wait.

![Output rate and cold request latency for the three KV readers on an ASUS Ascent GX10](docs/assets/muse-hkv-gx10.svg)

These are individual cold requests with a modified Muse Glimmer 1.5 30B NVFP4 pack. All three readers
returned the eight requested codes in order at each tested length. This is a narrow synthetic task.
In a [separate four-run comparison](docs/benchmarks/muse-hkv.md#controlled-comparison) using identical
131,072-token inputs and 201 output tokens, the mean decode rate went from 36.47 to 48.42 tokens/s
with HKV RAM. The GPU power limit was unavailable.

## Choose a KV reader

| Flag | What happens during generation |
| --- | --- |
| `--kv fp16` | Basalt's default. Every global key and value stays available to attention. |
| `--kv hkv` | Keep the FP16 archive in RAM. The GPU follows a page table to read the selected subset. |
| `--kv hkv-res` | RAM archive + HKV v0.9.0 Zero-Drop Value Moment Residuals and Theorem 1 Box∩Ball bounds. Recommended on high-RAM hosts (e.g. GX10). |
| `--kv hkv-nvme` | Keep selected pages in RAM and move older FP16 cells to a private, temporary file on the SSD. |
| `--kv hkv-stream` | Use adaptive staging, background reads and an FP16 archive for the live conversation. |
| `--kv hkv-stream-res` | Streamed FP16 archive + HKV v0.9.0 Zero-Drop Value Moment Residuals and Box∩Ball bounds. |
| `--kv hkv-stream-int8` | Streamed reader with a smaller, lossy INT8 archive (36 KiB/page). Keep FP16 attention and recent cells. |
| `--kv hkv-stream-wht4` | Streamed reader with HKV v0.9.0 mean-centered WHT-4 4-bit archive (20 KiB/page, ~4.06 GiB at 1M) + Zero-Drop Moment Residuals. |

With at least 65,536 completed prefix positions and usable query observations, HKV selects pages for
the 13 global layers. The 39 sliding-window layers keep their usual rings. Keep the same drafting and
batching settings when comparing runs. The selected pages can depend on where a decode window starts.
Use `--kv fp16` as the full-attention reference.

### KV memory for one long conversation

At 1,048,064 input tokens, the GX10 test used 36,927 active positions per global layer.
These estimates cover the global KV cache and persistent HKV buffers per slot. They exclude weights,
local layers, the drafter, conversation checkpoints, temporary host buffers and allocation rounding.

| During decode | RAM archive | NVMe archive |
| --- | ---: | ---: |
| Active FP16 data read by attention | 469 MiB | 469 MiB |
| Global KV storage in RAM, including active data and page reservation | ~13 GiB | ~520 MiB |
| Index, observations and scoring workspace at a 1,048,576-token limit | ~253 MiB | ~253 MiB |
| **Total global KV and HKV buffers in RAM** | **~13.24 GiB** | **~773 MiB** |
| Temporary archive on disk | 0 | 12.94 GiB |

Each global position costs 13 KiB across the 13 global layers. The active data is included in storage, so
count it only once. The RAM reader adds about 253 MiB to the full cache. The NVMe reader released
12.49 GiB of mapped pool memory after ingest and read back 429 MiB for this answer. Its peak
during ingest still includes the full cache. A new prompt can require restoring all cells.
The working set changes as the continuation grows.

The [streaming readers](docs/architecture/muse-hkv.md#streamed-text-ingest) use spare memory to
reduce repeated SSD reads during ingest. Cold pages take 64 KiB for FP16, 36 KiB for INT8, or
20 KiB for WHT-4 (~4.06 GiB at 1M context). All modes use the same active page count during decode;
the `*-res` and `hkv-stream-wht4` modes add ~78 MiB per slot at 1M context for page moment summaries
(`mu_k`, `mu_v`, `r_k`) and run the Tensor-Core residual pass in ~1.83 ms across all 13 global layers
for a 16-token DFlash-2 window on GB10 (< 1% decode overhead). A follow-up in streamed modes can miss
evidence, and exporting a conversation can still allocate a full host copy.

## Build and run

The tested configuration uses Arm64 Linux, a single NVIDIA GB10, CUDA 13.0 and Python 3.12.
Start from the repository root with a compatible [Muse Glimmer 1.5 NVFP4 pack](docs/models/museglimmer.md#pack).
Model weights are distributed separately. See the [build guide](docs/building.md) for prerequisites.

```sh
export MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4.basalt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=museglimmer -DBUILD_TESTING=ON
cmake --build build --parallel 8 --target python_env basalt basalt-bench
bin/basalt serve "$MODEL" --host 127.0.0.1 --port 8080 --alias muse-hkv-test \
  --kv hkv-res --max-context 1048576 --spec 16 --max-running 1
```

For streamed ingest use `--kv hkv-stream-res --kv-pool on --max-running 1` (or `--kv hkv-stream`). To opt into [archive
quantization](docs/precision/museglimmer.md#streamed-kv), replace `hkv-stream-res` with `hkv-stream-wht4` (4-bit + residuals)
or `hkv-stream-int8`. For the original NVMe reader
use `--kv hkv-nvme --kv-pool on --max-running 1`. Set `TMPDIR` to a private directory
on the intended SSD before starting the process. Allow at least 13 GiB of free space for the archive
at maximum context with FP16, 7.32 GiB with INT8, or 4.1 GiB with WHT-4, plus headroom. Disk modes need Linux direct I/O, anonymous temporary files and
CUDA virtual memory management. The archive contains model state. See [handling sensitive data](SECURITY.md).

## Check the port

Stop the example server before running the [native checks](tests/models/museglimmer). They exercise
the page table, archive rollover, restored cells, follow-up prompts and separate batch slots.
Use the same SSD-backed `TMPDIR` for the disk tests.

```sh
cmake --build build --parallel 8 --target museglimmer_hkv_parity museglimmer_hkv_archive_test museglimmer_hkv_session_test
BASALT_MUSEGLIMMER_PACK="$MODEL" ctest --test-dir build -R '^museglimmer_hkv_' --output-on-failure
```

Check that all ten tests ran. CTest can report skips when a GPU, model pack or direct I/O is unavailable.
The [retrieval cases](tests/models/museglimmer/retrieval) exercise a running server instead.
The [validation notes](docs/benchmarks/muse-hkv.md#validation) include a known discrepancy in the
upstream drafter test with the modified pack.

## Credits

Basalt and HorizonKV are MIT licensed. See [LICENSE](LICENSE) and
[third-party notices](THIRD_PARTY_LICENSES). Model weights have their own terms.
