# Experimental HorizonKV readers for Muse Glimmer

This fork of Basalt 0.10.0 adapts [HorizonKV](https://github.com/ashhart/HKV/tree/2cef2c7a1019070f5b498ab75566572eb8b85f57)
to Muse Glimmer 1.5 on a single Blackwell GPU. It keeps the supplied model weights unchanged and uses
Basalt's native FP16 attention. The design borrows the sink, hot suffix, retained pages, archived keys and min/max search from
HorizonKV. The CUDA scoring, page budget and refresh policy are specific to this model. There is no MLX
dependency or trained admission gate.

## Running

Build the Muse-only target with the [standard build](../building.md). The two opt-in cache modes use the same
model pack. The server marks both modes as lossy.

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
5. The RAM reader resolves positions from the table inside the existing tensor-core tile load. The SSD reader
   physically places the selected cells in the same order, rebases only the global positions and the global
   draft tree, and unmaps the unused extent. Both views keep the same reduction order on the same pages.
   A follow-up prompt restores the original archived cells before dense attention. This cannot undo differences
   in tokens or hidden states already produced by sparse decoding.

## Memory and accuracy

Both modes require space for full FP16 prefill. The global cells cost 13 KiB per position across the 13 layers,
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
```

The parity test compares the indirect reader with a materialized view and double-precision masked attention.
The archive test checks page scores, direct I/O, a rolling continuation and byte-exact restoration.
The model tests check released pool bytes, a second turn, slot reuse and batch versus solo logits. Check that
all hardware tests actually ran. The microbenchmark reuses one layer's data and reports effective logical KV
bandwidth. Whole-model throughput also depends on the MLP, speculative acceptance and prompt length.
