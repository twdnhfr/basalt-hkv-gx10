# Experimental HorizonKV readers for Muse Glimmer

This fork of Basalt 0.10.0 adapts [HorizonKV](https://github.com/ashhart/HKV/tree/2cef2c7a1019070f5b498ab75566572eb8b85f57)
to Muse Glimmer 1.5 on a single Blackwell GPU. It keeps the supplied model weights unchanged and uses
Basalt's native FP16 attention. The design borrows the sink, hot suffix, retained pages, archived keys and min/max search from
HorizonKV. The CUDA scoring, page budget and refresh policy are specific to this model. There is no MLX
dependency or trained admission gate.

## Running

Build the Muse-only target with the [standard build](../building.md). All four opt-in cache modes use the
same model pack. The server marks them as lossy.

```sh
cmake -S . -B build -DBASALT_MODELS=museglimmer -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8 --target python_env basalt basalt-bench
bin/basalt serve "$MODEL" --host 127.0.0.1 --kv hkv --max-context 1048576 --spec 16
```

* `--kv fp16` keeps the standard full-context reader and remains the default.
* `--kv hkv` leaves the FP16 cells in the pool and uses a separate device page table per slot and global layer.
  Each batch segment supplies its own positions, memory view and refresh query.
* `--kv hkv-nvme` moves cold pages to an anonymous direct-I/O file in the process's temporary directory.
  It requires one slot, `--kv-pool on`, CUDA virtual memory management and a filesystem supporting private
  unbuffered temporary files. Set `TMPDIR` to a private directory on the intended local SSD. The file is released
  when the archive closes. A new prompt can require enough memory to restore all FP16 cells.
* `--kv hkv-stream` uses the same disk requirements. For long text prompts it stages one global layer
  at a time. It keeps the file open during follow-up questions about the live prefix.
* `--kv hkv-stream-int8` uses that reader with [lossy INT8 pages](../precision/museglimmer.md#streamed-kv).
  Device-side attention consumes reconstructed FP16 cells.

## Data flow

1. Basalt reads the prompt using its existing attention. All 39 sliding-window layers keep their usual positions
   and ring buffers. Only the 13 global layers, whose keys have no rotary embedding, can use a compact view.
2. With a completed prompt prefix of at least 65,536 positions, the decoder scores 64-token pages separately
   in each global layer. FP16 tensor cores compute maximum query-key scores from up to 16 sampled queries in the
   most recent prompt chunk, using at most 64 rows. A short final window supplies its root query.
   Scores are normalized within each head and query before pooling. In the absence of a
   usable observation the reader stays dense.
3. Each layer retains 512 cold pages, including the first 256 tokens, regularly spaced samples and attention
   peaks with neighboring spans. Unusually informative 12-token spans, scored by token frequency relative to
   the document, can occupy up to two thirds of the budget. This helps keep definitions reached via a second
   lookup. The live suffix starts at 4,096 to 4,159 positions and rolls forward in groups of 4,096.
4. At decode window boundaries roughly every 128 tokens, the latest committed root query scores page bounds
   with the positive query coordinates against key maxima and the negative coordinates against key minima.
   Up to 16 pages per layer can change. Keeping the highest upper bounds is a heuristic. There is no guarantee
   that every true maximum is kept. A different window size or a different number of accepted draft tokens can
   change which root query is observed. Compare identical window schedules when testing reader parity.
5. The RAM reader resolves positions from the table inside the existing tensor-core tile load. The SSD readers
   place the selected cells in the same order, rebase only the global positions and the global draft tree,
   and unmap the unused extent. Both views keep the same reduction order on the same pages.
   With `hkv` and `hkv-nvme`, a follow-up prompt restores dense attention. This cannot undo differences
   in tokens or hidden states already produced by sparse decoding.

## Streamed text ingest

`hkv-stream` adapts HorizonKV 0.2.1's
[layer-wise prefill](https://github.com/ashhart/HKV/blob/d710a7cc35360f8bf12a35a313c41e9d834de11a/palimpsest/mlx_x0/engine.py#L1603-L1610)
to Muse's alternating local and global layers. The first 65,536 positions can run densely in the regular
pool. Its global mapping covers at most 67,584 positions, including space for a transition chunk. Longer
prompts use tiles of consecutive chunks on the original 2,048-token grid.

For each tile the reader stages the chronological FP16 cache of one global layer. It runs the preceding
local layers and that global layer over each chunk, saves the new complete pages and advances to the
next group. Residuals stay in FP32 across groups. Only the last chunks that can reach the DFlash ring
need draft accumulators. A short piece still uses the regular A16 window. The final selection probes the
actual keys of each layer before the staging buffer is released.

The load plan budgets `length × 1,024 + (residual rows + draft rows) × embedding width × 4` bytes
for staging, with up to 49,152 residual rows. The compact pool, index and optional 4.5 MiB INT8
conversion buffer are separate. After releasing the dense prefix, the reader checks the room left
after model reserves. It can grow the staging allocation up to twice its initial budget, limited
by the rest of the prompt, one eighth of that room and a 4 GiB target for combined global KV
allocations. The initial budget remains the floor and is retried if the larger allocation fails.
The target excludes weights, local rings, general model scratch and host buffers.

Tiles are planned from the end and executed in chronological order. Earlier tiles can reuse the
space reserved for future KV cells. Each tile reads the older prefix again from the SSD. The SSD
traffic can greatly exceed the file size. Neither memory nor computation stays constant as context grows.

### Background reads

The streaming readers adapt the [asynchronous prefetch idea from HorizonKV 0.4.1](https://github.com/ashhart/HKV/blob/v0.4.1/horizonkv/direct_io.py#L393-L427)
to the native anonymous file. One worker reads the next slab of up to 128 pages while the current
one transfers to the GPU. It can fetch the first slab of the next global layer during computation.
For a question, reads of missing pages overlap the copying of existing pages. A refresh queues
one layer's selected pages during scoring of the next. The worker has no CUDA state and is joined
on all exits. Prefetched bytes are a subset of read bytes. The counter measures successful queued
reads and makes no claim about time saved.

Each INT8 page contains 64 records of 576 bytes. Each record stores 512 codes and eight slots
of eight bytes each for FP16 peaks with zero padding. Pages remain aligned for direct I/O.
The reader seals complete pages only and reports the numbers of sealed and live positions separately.

## Resuming a question

The [shared-prefix idea](https://github.com/ashhart/HKV/blob/d710a7cc35360f8bf12a35a313c41e9d834de11a/palimpsest/mlx_x0/qwen4_hkv.py#L393-L451)
is implemented inside a single session. Each global layer keeps 384 pages chosen from the sealed text
alone, plus a recent contiguous suffix. The previous branch's 128 question-specific pages are hidden
from the incoming rows. A three-token phrase can trigger retrieval as soon as its matches and their
neighbors fit within a single refresh budget. Otherwise the reader waits for up to 64 committed rows,
processed in windows of at most 16. A longer question gets a final selection at its decode boundary.

Up to 32 question-specific slots can hold matching phrases and neighboring pages. The remaining
slots are divided between the direction-dependent endpoint score and the midpoint score of the
existing FP16 boxes. This adapts the
[two-channel ranking](https://github.com/ashhart/HKV/blob/d710a7cc35360f8bf12a35a313c41e9d834de11a/palimpsest/mlx_x0/l4_archive.py#L704-L808).
Both channels use the same observations and scoring buffer. The CUDA implementation uses heuristic
ranking without a floating-point rounding guarantee. Pages already in the pool can be copied locally.
Only missing pages require file reads. The regular decode refresh changes at most 16 slots per layer.

Rewinding into a sealed region reloads a short suffix. A rewind below the threshold can restore the
requested prefix densely. Explicit conversation export and import move one layer at a time through
device scratch, while the host image still holds all saved global cells. The private file closes on
reset. This reader provides no durable prompt cache across process restarts. Long inputs containing
image embeddings can use compact attention even on their first read.

## Memory and accuracy

`hkv` and `hkv-nvme` require space for full FP16 prefill. The global cells cost 13 KiB per position across the 13 layers,
up to 13 GiB per slot. Approximately 36,864 positions are active just after selection, about 468 MiB of global
cells, plus any partially filled page. The pool can retain a little more to cover the next rollover. Each slot
also reserves its own index, observation rows and scoring scratch. At a 1,048,576-token limit these take
approximately 208 MiB, 13 MiB and 32 MiB respectively, before allocation rounding. The index scales with the
configured context. Model weights, window rings, drafting and prompt scratch are separate.

The [GX10 measurements](../benchmarks/muse-hkv.md) separate time to first token, output speed and KV storage.
The optimization targets output generation. It does not extend the model's context limit. Cold ingest, indexing,
archive writes and later restoration all have a cost. Keep a full FP16 reference for tasks that require precise
retrieval. Compare the same input IDs and output limit, particularly when a response contains more reasoning.

## Validation

```sh
cmake --build build --parallel 8 --target museglimmer_hkv_parity museglimmer_hkv_archive_test museglimmer_hkv_session_test
BASALT_MUSEGLIMMER_PACK="$MODEL" ctest --test-dir build -R '^museglimmer_hkv_' --output-on-failure
build/museglimmer_hkv_parity --bench-pooled
build/museglimmer_hkv_archive_test --bench
```

The parity test compares the indirect reader with a materialized view and double-precision masked attention.
The archive tests check page scores, direct I/O, failed reads, a rolling continuation and byte-exact
restoration of the stored representation. They also compare INT8 packing against a double reference.
The model tests check released pool bytes, a second turn, slot reuse and batch versus solo logits. The
stream test also compares FP16 cells and first logits, then checks long branches and conversation import.
Check that all hardware tests actually ran. The microbenchmarks reuse one layer's data and report effective logical
bandwidth. Whole-model throughput also depends on the MLP, speculative acceptance and prompt length.
