# Muse Glimmer on the ASUS Ascent GX10

The largest effect was during generation. At 1,048,064 input tokens the NVMe reader freed
12.49 GiB of mapped KV memory and generated 58.7 tokens/s. That cold request took 33 min 57 s
in total. Full FP16 took 34 min 12 s. Both spent almost all of the time reading the prompt.

[Cold runs](muse-hkv-gx10.json) · [Release checks](muse-hkv-checks.json) ·
[Reproduction steps](../../tests/models/museglimmer/retrieval) ·
[Page selection](../architecture/muse-hkv.md)

## Test conditions

- One NVIDIA GB10, Arm64 Linux, driver 580.196.07, CUDA 13.0.88, Release build for SM 121.
  The GPU reported no power limit in watts. Long prompts experienced thermal throttling.
- A modified Muse Glimmer 1.5 30B NVFP4 pack with DFlash 2 was used throughout. Its SHA-256 is
  in the measurements. The published Muse pack may give different answers.
- The HTTP sweep used one slot, a 1,048,576-token limit, a draft window of 16, temperature zero,
  reasoning effort set to none and a maximum of 448 generated tokens for the code task.
  Each reader received the same input at each length. All cold requests reused zero prompt tokens.
- The original baseline used [Basalt v0.10.0](https://github.com/jesdga95/basalt/tree/v0.10.0).
  Its exported source lacked Git metadata, so its binary reported `unknown`. Commit `baf9abdea`
  in this fork has the same native source, headers, build files, server, dependencies and tests as
  the original HKV run. The data file identifies the measured binaries by SHA-256. The subsequent
  [validation](#validation) used fresh builds with Git metadata and updated Python dependencies.

## Cold requests

![Decode rates and time to first token on the GX10](../assets/muse-hkv-gx10.svg)

These are engine output tokens/s, including reasoning tokens, with one request per cell.
The output lengths in the last column follow the same FP16, RAM, NVMe order.

| Input tokens | FP16 | HKV RAM | HKV NVMe | Generated tokens |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 58.3 | 51.5 | 51.5 | 201 / 201 / 201 |
| 131,072 | 42.8 | 55.2 | 54.0 | 201 / 201 / 201 |
| 262,144 | 31.6 | 55.9 | 54.6 | 254 / 184 / 184 |
| 524,288 | 17.3 | 60.5 | 59.4 | 254 / 248 / 248 |
| 1,048,064 | 10.6 | 60.1 | 58.7 | 248 / 185 / 185 |

The 32,768-token case stays below the selection threshold. The rate spread there illustrates the
variation possible even with dense attention. Draft acceptance, clocks and the generated sequence can
change throughput. At 262,144 tokens another Basalt instance was active during the first NVMe run.
The table keeps that result. A repeat reached 56.8 tokens/s with the same input and 184 output tokens.

| Cold request at 1,048,064 tokens | First token | Full response | Correct codes |
| --- | ---: | ---: | ---: |
| FP16 | 2,028.56 s | 2,052.11 s | 8/8 |
| HKV RAM | 2,122.11 s | 2,125.27 s | 8/8 |
| HKV NVMe | 2,033.87 s | 2,037.10 s | 8/8 |

The server measured time to first token. The client measured the entire request. Repeated generation
over an existing prefix is a separate workload.

## KV memory

Each global position holds 13 layers × 2 tensors × 2 KV heads × 128 components × 2 bytes = 13 KiB.
Selection happened at 1,048,063 completed prefix positions, one position before the full input length.
It retained 512 pages of 64 positions plus 4,159 recent positions. Across all global layers those
36,927 positions occupy 468.8 MiB.

- **RAM** retains the full FP16 allocation. At this input length the global cells occupy about
  12.99 GiB. The persistent HKV buffers add about 253 MiB per slot at the configured limit.
- **NVMe** nominally reserves 40,960 resident positions for selection and suffix growth, or 520 MiB.
  With the same index and workspace this gives about 773 MiB. The anonymous archive held 12.94 GiB.
  Its first page-in read 416 MiB. One refresh increased the total to 429 MiB.

The buffer estimate includes 208 MiB of index bounds, 13 MiB of query observations and 32 MiB for
scoring. Allocation rounding and temporary host buffers are additional. The measured 12.49 GiB release
comes from the change in physical pool backing. It says nothing about total process memory or peak usage
during ingest. Both modes need the full FP16 cache for prefill. A new prompt can require restoring it.

## Retrieval and accuracy

Each cold prompt contained eight seven-digit codes at different depths. The question requested all
eight in shuffled order. All 15 answers matched the ordered list. A second seed tested two 131,072-token
tasks, a lookup among 128 records and a two-step lookup through TypeScript aliases. Each reader returned
8/8 values on each task. The synthetic answers occupy very little of the input and may be unusually easy
for a policy that reserves pages containing rare spans.

The follow-up test used a conversation cache. After the first answer gave two codes, a second message
asked for the other six. Each of the following runs returned all six.

| Reader | Reused tokens | New prompt tokens | First token | Full response |
| --- | ---: | ---: | ---: | ---: |
| RAM | 131,042 | 74 | 0.48 s | 3.22 s |
| NVMe | 131,042 | 74 | 2.23 s | 5.07 s |
| RAM | 1,044,450 | 74 | 1.68 s | 4.93 s |

The [quality suite](../precision/quality-suite.md) evaluated 417 conversations and 322,164 assistant
positions. The FP16 and RAM runs produced identical top-256 score files. This checks short contexts
only. The 32,768-token evaluation limit is below the 65,536-position HKV threshold.
The suite cannot establish long-context accuracy. A correctly archived key can still be left out
of attention, and sparse decoding can change later hidden states even after an exact cache restore.

## Controlled comparison

For the release check we built the baseline at `a4cfc94f79` and the fork at `4e7ebb05f4`.
We regenerated the 131,072-token input with the [fixture exporter](../../tests/models/museglimmer/retrieval/fixtures.py)
from `28f8528a00` and checked that every byte matched the earlier fixture. Each run started a fresh
engine, using the same pack, GPU, input IDs, seed 1, draft window 16 and `--reproducible` setting.
All weights fit on the GB10 with no expert spill. The GPU exposed no power limit in watts.

| Run | Reader | Output tokens | Tokens/s | ms per window | Passes/s |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | FP16 | 201 | 36.55 | 141.01 | 7.09 |
| B1 | HKV RAM | 201 | 48.39 | 103.85 | 9.63 |
| B2 | HKV RAM | 201 | 48.45 | 103.72 | 9.64 |
| A2 | FP16 | 201 | 36.39 | 141.64 | 7.06 |

Mean decode speed rose from **36.47 to 48.42 tokens/s** on this input, a 32.8% increase.
Mean time per window fell from 141.32 to 103.78 ms. Each FP16 run took 39 windows and each RAM
run took 40. Two runs per reader describe this workload only. The [release measurements](muse-hkv-checks.json)
include both revisions, the exact fixture and binary hashes, temperature readings and the per-run engine counters.

The original 131,072-token comparison used a fixed token-ID file and separate engine launches.
The order was FP16, HKV RAM, HKV RAM, FP16. All four runs generated 201 tokens. Output rates
were 36.02, 46.51, 47.65 and 35.99 tokens/s. The short built-in conversation measured
49.79 tokens/s on average for FP16 and 49.77 for RAM. The short test used another input.

## Validation

The release check used the same modified pack and a clean clone on the GX10. The upstream and
fork builds used the same compiler, architecture, Release mode and warnings-as-errors setting.
The fork used Pillow 13.0.0, pypdf 7.4.2 and Python 3.12.3.

| Check | Result |
| --- | --- |
| Linux CPU tests | 131 passed, 4 disabled |
| Muse GPU tests | 13 passed, including all 4 HKV tests. One upstream drafter test failed. |
| Compute Sanitizer | Zero memcheck errors in the HKV parity and archive tests with 65,536 bytes of padding |
| Python tests, including the offline fixture checks | 3,397 passed, 68 skipped |
| Fresh NVMe HTTP request, 131,072 tokens | 8/8 in order, 201 output tokens, zero reused tokens |

The only GPU failure was `museglimmer_draft`. This upstream test compares a fixed 15-token draft
against a reference using a 1,024-position context. The modified pack disagreed on 9 IDs and its
maximum confidence difference was 0.5907. Unmodified Basalt v0.10.0 produced the same 15 IDs and
the same printed confidences as the fork. The HKV reader is inactive in this test. The original
expectations and thresholds remain in place.

The four HKV GPU checks cover masked attention, page selection, archive rollover, byte-exact
restoration, a second turn, slot reuse and batch versus solo logits. The fixed-page parity result
does not guarantee identical outputs when drafting changes the schedule of future page selections.
