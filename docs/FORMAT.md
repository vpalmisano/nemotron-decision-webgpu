# `nemotron-decision-webgpu` export format (version 1)

Written by `python/nemotron_webgpu/export.py`, read by `src/gpu/runtime.ts`.

## Files

| File | Contents |
| --- | --- |
| `manifest.json` | Model config, RoPE tables, decision config, prompt strings, tensor index (see `src/manifest.ts`) |
| `tokenizer.json`, `tokenizer_config.json` | Copied from the checkpoint |
| `embed-NN.bin` | Embedding table, split into row chunks (default 16384 rows) |
| `layer-NN.bin` | One decoder layer per file |
| `head.bin` | Final RMSNorm weight and the `lm_head` rows of the label tokens |

Each tensor sits at a 256-byte-aligned offset. `manifest.tensors[name]` gives `file`,
`offset`, `byteLength`, `dtype` and `shape`. `manifest.files` lists byte lengths and
SHA-256 hashes.

## Tensors

| Name | dtype | Shape | Notes |
| --- | --- | --- | --- |
| `embed.{c}.q` / `.s` | q4/q8, f16 | `[rows, H]`, `[rows, H/32]` | rows `start..start+rows` (`manifest.embedding.chunks`) |
| `layers.{i}.attn_norm`, `layers.{i}.mlp_norm` | f32 | `[H]` | |
| `layers.{i}.qkv.q` / `.s` | q3/q4/q8 | `[(nh + 2·nkv)·hd, H]` | rows: q, then k, then v |
| `layers.{i}.o.q` / `.s` | q3/q4/q8 | `[H, nh·hd]` | |
| `layers.{i}.gate_up.q` / `.s` | q3/q4/q8 | `[2·I, H]` | rows interleaved: gate₀, up₀, gate₁, up₁, … |
| `layers.{i}.down.q` / `.s` | q3/q4/q8 | `[H, I]` | |
| `final_norm` | f32 | `[H]` | |
| `head_rows` | f32 | `[n, H]` | `lm_head` rows for `manifest.head.tokenIds` |

## Quantization

Symmetric and group-wise along the input dimension, with a group size of 32 and one f16
scale per group: `w = q · scale`.

- **q4**: 8 codes per little-endian u32, code `j` in bits `[4j, 4j+4)`, two's complement (−8…7).
- **q8**: 4 codes per u32, code `j` in bits `[8j, 8j+8)`, two's complement.
- **q3**: 3 u32 per group of 32 codes. Word 0 holds the low two bits of codes 0…15 (code
  `j` in bits `[2j, 2j+2)`), word 1 the low two bits of codes 16…31, word 2 the high bit of
  code `j` in bit `j`. The 3-bit value `v` is two's complement: `q = (v ^ 4) − 4` (−4…3).
  Decoder-layer weights only; embeddings are q4 or q8.
- **Scales**: a row-major `[N, K/32]` f16 array, padded to 4 bytes. Shaders read it as
  `u32` and use `unpack2x16float`.

For q3 and q4, the export searches clipping ratios per group (21 and 16) and keeps the
one with the lowest squared error.

Each tensor's dtype is authoritative, so one export can mix widths.
`manifest.quantization.tensorBits` records the width of each decoder-layer tensor kind
(for example `{"qkv": 4, "o": 4, "gate_up": 3, "down": 4}`). `manifest.quantization.gptq`
is `null`, or `{tensors, calibrationTokens}` when those tensors were quantized with GPTQ:
columns are quantized left to right, and each column's rounding error is spread over the
remaining columns using the inverse of `H = Σ x xᵀ`, the Gram matrix of the layer inputs
collected by running the BF16 model over calibration prompts.

## RoPE

`manifest.rope.invFreq` is the inverse-frequency vector that Transformers'
`ROPE_INIT_FUNCTIONS["yarn"]` computes. `attentionScaling` multiplies cos and sin.
Ministral 3 also scales queries by
`1 + llama4ScalingBeta · log(1 + floor(position / originalMaxPositionEmbeddings))`.
