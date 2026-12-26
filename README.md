# Basalt HKV

Experimental long-context decoding for **Muse Glimmer 1.5** on a single NVIDIA Blackwell GPU.
This fork adapts [HorizonKV](https://github.com/ashhart/HKV/tree/2cef2c7a1019070f5b498ab75566572eb8b85f57)
to [Basalt 0.10.0](https://github.com/jesdga95/basalt/tree/v0.10.0) in C++ and CUDA.
The tested machine was an ASUS Ascent GX10 with a GB10, Arm64 Linux and CUDA 13.0.

[Architecture](docs/architecture/muse-hkv.md) · [Muse model](docs/models/museglimmer.md) ·
[Original Basalt README](README.basalt.md)

## Choose a KV reader

| Flag | What happens during generation |
| --- | --- |
| `--kv fp16` | Basalt's default. Every global key and value stays available to attention. |
| `--kv hkv` | Keep the FP16 archive in RAM. The GPU follows a page table to read the selected subset. |
| `--kv hkv-nvme` | Keep selected pages in RAM and move older FP16 cells to a private, temporary file on the SSD. |

Both HKV readers use **full FP16 prefill**. With at least 65,536 prefix positions and usable query
observations, they select pages for the 13 global layers. The 39 sliding-window layers keep their usual rings.
Page selection can change answers. Use `--kv fp16` when you need the full-attention reference.
Keep the same drafting and batching settings when comparing runs. The page selection can depend on
where a decode window starts.

### KV memory for one long conversation

At 1,048,064 input tokens, the GX10 test used 36,927 active positions per global layer.
These figures cover the global KV cache and HKV-specific buffers only. Weights, the local layers,
the drafter, conversation checkpoints and general runtime memory are excluded.

| During decode | RAM archive | NVMe archive |
| --- | ---: | ---: |
| Active FP16 data read by attention | 469 MiB | 469 MiB |
| Global KV storage in RAM, including active data and page reservation | ~13 GiB | ~520 MiB |
| Index, observations and scoring workspace at a 1,048,576-token limit | ~253 MiB | ~253 MiB |
| **Total global KV and HKV buffers in RAM** | **~13.24 GiB** | **~773 MiB** |
| Temporary archive on disk | 0 | 12.94 GiB |

Each global position costs 13 KiB across all layers. The active data is included in storage, so
count it only once. The RAM reader adds about 253 MiB to the full cache. The NVMe reader released
12.49 GiB of mapped pool memory after ingest and read back 429 MiB for this answer. Its peak
during ingest still includes the full cache. A new prompt can require restoring all cells.
The working set changes as the continuation grows.

## Build and run

Use a compatible Muse Glimmer 1.5 NVFP4 `.basalt` pack. Supply the path through `MODEL`.
The repository contains no weights. See the [build guide](docs/building.md) for toolchain details.

```sh
export MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4.basalt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=museglimmer -DBUILD_TESTING=ON
cmake --build build --parallel 8 --target basalt basalt-bench
bin/basalt serve "$MODEL" --host 127.0.0.1 --port 8080 --alias muse-hkv-test \
  --kv hkv --max-context 1048576 --spec 16 --max-running 1
```

For disk paging, change the reader to `--kv hkv-nvme` and set `TMPDIR` to a private directory on
the target NVMe filesystem. This mode needs Linux direct I/O with anonymous temporary files,
CUDA virtual memory management, a growable KV pool and a single slot.

## Check the port

The [native tests](tests/models/museglimmer) exercise the page table, archive rollover, restored
cells, a follow-up prompt and isolated batch slots. A GPU and a model pack are needed for the
end-to-end cases. Run the tests separately from timed model requests.

```sh
cmake --build build --parallel 8 --target museglimmer_hkv_parity museglimmer_hkv_archive_test museglimmer_hkv_session_test
BASALT_MUSEGLIMMER_PACK="$MODEL" ctest --test-dir build -R '^museglimmer_hkv_' --output-on-failure
```

See the [synthetic retrieval cases](tests/models/museglimmer/retrieval) to check a live server.
The native HKV code was tested with a modified Muse Glimmer 1.5 NVFP4 pack. The GX10 runs used
the Python dependencies shipped with Basalt 0.10.0. This source patch updates Pillow and pypdf.
The updated dependencies were tested separately on macOS with Python 3.12.

## Credits

Basalt and HorizonKV are MIT licensed. See [LICENSE](LICENSE) and
[third-party notices](THIRD_PARTY_LICENSES). Model weights have their own terms.
