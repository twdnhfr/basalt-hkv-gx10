# Muse Glimmer 1.5 precision

Where Muse Glimmer 1.5 rounds and how its output compares. Guide: [Muse Glimmer 1.5](../models/museglimmer.md). Pack:
[model file](../model-file/museglimmer.md).

The weight and accuracy figures below describe the upstream release pack. The
[GX10 evaluation](../benchmarks/muse-hkv.md) used a modified pack and reports the HKV results separately.

## Summary

- **The weights are Meta's NVFP4 release, bit for bit.** The converter's verify step rebuilds every release tensor from
  the pack and compares bytes ([model file](../model-file/museglimmer.md#metas-bits-unchanged)).
- **Decode is A16:** every product takes the release's NVFP4 weights against bf16 activations. Teacher-forced on eight chat
  prompts, the engine's decode matches an fp32 reference of the same weights and activations to mean KLD 0.00007 (top-1
  99.6%; the misses are near-ties).
- **The prompt path runs W4A4:** the MLP's activations rounded to NVFP4 with the release's static input scales (the
  release's recipe), the attention projections' with per-token scales; the embedding stays A16 and the prompt path runs no
  head. Reading the attention's projections in 4 bits costs 0.008 KLD on the rows after a prompt and reads a 16K prompt about
  half again as fast ([guide](../models/museglimmer.md#arithmetic)).
- **Against the BF16 model** over quality suite v2 (`--kv int8`, decode): mean KLD 0.0493, top-1 93.09%
  ([below](#quality-suite)).
- **Greedy decoding with the standard readers** gives the same tokens across slots, drafting settings and GPU splits.
  The experimental HKV readers use single-GPU, window-dependent page selection. Identical output across different
  window schedules has not been established for these readers.

## Streamed KV

The [streamed reader](../architecture/muse-hkv.md#streamed-text-ingest) stores the same FP16 keys and values
as `hkv-nvme`. A fresh text prompt uses the original chunk boundaries, activation formats and full global
attention. The native stream test compares every saved global cell and the first logit vector against
`hkv-nvme`, including a short A16 tail. That reference already uses sparse attention during generation.

`hkv-stream-int8` reduces file traffic by quantizing only sealed global pages. Each group of 64
FP16 values shares its absolute peak. The encoder rounds to the nearest signed code between -127
and 127. `hkv-stream-wht4` further shrinks sealed pages to 20 KiB (4-bit) by subtracting each page's
mean key/value (`mu_k`, `mu_v`), applying an orthonormal size-64 Walsh-Hadamard transform per 64-channel
block, and quantizing to signed 4-bit codes (`[-7, 7]`) with per-16-channel FP16 scales; decoding reverses
the transform and adds `mu_k`/`mu_v` back at full LPDDR5X bandwidth (~273 GB/s on GB10). In both compressed
modes, the working set and page summaries use the same FP16 reconstruction that later reads produce, while
the active GPU cache, recent suffix and sliding windows stay FP16. This differs from
`--kv int8` / `--kv nvfp4`, which also quantize live cells.

On the GX10 with Muse Glimmer 1.5 30B NVFP4 at 131K real code/docs tokens (32 teacher-forced steps,
`--spec 0`, measured against `--kv fp16`): `hkv` scored mean KLD `0.0221` (top-5 `32/32`), `hkv-res` and
`hkv-stream-res` scored `0.0236` (bit-identical to each other, top-5 `32/32`), `hkv-stream-int8` scored
`0.0363` (top-5 `31/32`), and `hkv-stream-wht4` scored `0.0539` (top-5 `30/32`, lower max KLD `0.257` vs
`0.316` for INT8). On 131K exact retrieval (`recall.py`, `holdout.py`, ledger, `--spec 16`), `hkv-res`,
`hkv-stream-int8`, and `hkv-stream-wht4` all passed 24/24.

Loss can start during the first long prompt. Earlier pages may be reconstructed before later rows
read them. Memory availability can change the tile boundaries and thus which rows see a quantized
prefix. Rewinding after a long continuation can expose quantization of a formerly live page. Compare
the same input IDs and window schedule when evaluating the effect.

On the GX10 with a modified Muse Glimmer 1.5 30B pack, both streaming readers recovered all 20
sampled seven-digit values from 500 records in a 65,536-token document. The full 16-token greedy
outputs matched between readers for 18 of 20 questions with drafting off. A separate INT8 chat
with 1,044,452 input tokens and a draft window of 16 recovered two codes on the first turn and the
other six on the second. These are targeted retrieval checks. They do not measure unrestricted
long-context generation quality.

When resuming an archived prefix, attention during the new prompt can exclude earlier pages. Query scores
from box endpoints and midpoints guide that choice. Neither channel guarantees recall. A missed page can
change the new hidden states even if a later refresh retrieves it. The short quality suite runs below the
65,536-position threshold. Evaluate cached questions separately and use `fp16` for full attention.

## Weights

| Tensors | Stored as | From the release |
| --- | --- | --- |
| Attention projections (q, gate, k, v stacked; o), MLP, embedding, head | NVFP4 planes (E2M1, an E4M3 scale per 16 values, the FP32 tensor scale) | the release's bytes, re-laid out losslessly |
| Norms | BF16 | as stored |
| The MLP's input scales | FP32 | as stored |

## Activations

The release trains the MLP's activations to NVFP4 (quantization-aware distillation) and serves the attention projections and
the head in BF16; it also allows W4A16 on hardware without NVFP4 activations. Both are measured here against the BF16 base
model ([meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)), fp32 on the CPU,
on eight chat-templated prompts (chat, code, a C bug fix, Spanish, Chinese, arithmetic, verse; 1,409 positions):

| NVFP4 weights with | mean KLD vs BF16 | median | p99 | top-1 vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| bf16 activations (A16) | 0.171 | 0.076 | 1.72 | 80.98% |
| MLP activations NVFP4, per-token scale (the training recipe) | 0.209 | 0.092 | 1.56 | 75.80% |
| MLP activations NVFP4, the release's static input scales (as ModelOpt runtimes serve it) | 0.209 | 0.092 | 1.52 | 78.28% |

A16 is closer to the base on every prompt. Decode runs A16; a prompt chunk runs the MLP with static-scale NVFP4 activations,
which reads long prompts at several times the A16 rate.

## The prompt path

Eight prompts: the first 101 tokens through the prompt path, then the next 601 rows scored by A16 decode (teacher-forced):

| Prompt path | vs A16: KLD / top-1 | vs MLP-NVFP4 static: KLD / top-1 | vs BF16: KLD / top-1 |
| --- | --- | --- | --- |
| MLP W4A4 (static scales), attention A16 | 0.0083 / 94.3% | 0.063 / 86.7% | 0.166 / 80.9% |
| MLP and attention W4A4 (per-token scales) | 0.0297 / 91.4% | 0.090 / 85.7% | 0.181 / 80.0% |

Rounding the attention's projections too moves the rows after the prompt three to four times as far.

## KV cache

The experimental [HorizonKV readers](../architecture/muse-hkv.md) keep FP16 cells and approximate attention
by selecting pages for long-context decode. The short-context results below do not measure that approximation.

`--kv fp16` (the default) keeps the keys and values in fp16; `int8` keeps signed 8-bit codes with an fp16 scale per 64
channels (272 bytes per position and layer against 512); `fp8` unit-scale E4M3; `nvfp4` stores the 13 global layers as Meta
publishes the cache (E2M1 codes, an E4M3 scale per 16 channels, 144 bytes) and keeps the window layers' rings fp16.
Eight prompts as above, against A16:

| `--kv` | mean KLD | top-1 |
| --- | ---: | ---: |
| fp16 | 0.0083 | 94.3% |
| int8 | 0.0098 | 94.5% |
| fp8 | 0.0168 | 93.3% |

## Quality suite

[Quality suite v2](quality-suite.md) against Meta's BF16 model (meta-models/Muse-Glimmer-1.5-30B; the BF16 model wrote the
conversations' assistant turns and its own reference), 417 conversations, 322,164 assistant rows, `--kv int8`, `--spec 0`,
each row scored through decode. Error bars are the conversation bootstrap's.

| | rows | mean KLD | top-1 |
| --- | ---: | ---: | ---: |
| chat | 176,421 | 0.0587 | 91.74% |
| code | 57,777 | 0.0267 | 96.15% |
| long | 7,007 | 0.0456 | 94.38% |
| multi | 55,328 | 0.0607 | 91.98% |
| reason | 17,720 | 0.0116 | 97.57% |
| tools | 7,911 | 0.0106 | 97.62% |
| all | 322,164 | 0.0493 +- 0.0012 | 93.09 +- 0.16% |

PPL ratio 1.071 +- 0.002. With `--kv nvfp4` the same rows score mean KLD 0.0538 +- 0.0013, top-1 92.74 +- 0.16%, PPL ratio
1.077 +- 0.002 (chat 0.0636 / 91.37%, code 0.0311 / 95.70%, long 0.0567 / 93.76%, multi 0.0648 / 91.64%, reason 0.0132 /
97.45%, tools 0.0119 / 97.78%). The reference is in the
[quality dataset](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/main).
