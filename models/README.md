---
license: openmdw-1.1
license_link: LICENSE
base_model: nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
base_model_relation: quantized
pipeline_tag: text-classification
language:
- en
- multilingual
tags:
- nvidia
- nemotron-3.5
- decision-model
- classification
- webgpu
- browser
- quantized
- int4
- int8
---

# Nemotron 3.5 Decision 8B · WebGPU

[NVIDIA Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
quantized for in-browser inference with WebGPU. Runs locally on the user's GPU — requests never
leave the browser.

These files are loaded by the TypeScript library and demo in
[vpalmisano/nemotron-decision-webgpu](https://github.com/vpalmisano/nemotron-decision-webgpu).
They are **not** loadable with `transformers`; use the original checkpoint for PyTorch, vLLM or SGLang.

## Variants

| Folder | Linear weights | Embeddings | Size | Fidelity vs BF16 |
|---|---|---|---|---|
| [`nemotron-8b-q4/`](./nemotron-8b-q4) | int4, group 32 | int4 | 4.2 GiB | confident answers (BF16 ≥ 0.99) within 0.01; borderline answers can move up to ~0.3 |
| [`nemotron-8b-q3/`](./nemotron-8b-q3) | int3 MLP (gate/up, down), int4 attention (GPTQ) | int4 | 3.5 GiB | mean \|Δp\| 0.040 (q4: 0.034); ambiguous questions can flip |
| [`nemotron-8b-q8/`](./nemotron-8b-q8) | int8, group 32 | int8 | 7.9 GiB | all answer probabilities within 0.026 |

Start with `nemotron-8b-q4`. Use `nemotron-8b-q3` to stay under 3.5 GiB of memory
(integrated GPUs, phones, 8 GB machines), and `nemotron-8b-q8` when you care about borderline
cases.

## What the model does

Nemotron 3.5 Decision answers structured questions about a piece of context (the *state*) with
probabilities instead of generated text. Three question types are supported:

- `noul` — yes/no
- `choice` — pick one of several named options
- `score` — pick a point on an ordered scale

Each question is answered in a single forward pass by reading the logits at a mask token,
restricted to the label tokens of that question. See the
[original model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) for the
request format, intended uses, limitations, bias, safety and privacy information — all of it
applies to these weights too.

## Usage

Build the library from the GitHub repository (`npm install && npm run build`; package name
`@vpalmisano/nemotron-decision-webgpu`), then:

```ts
import { NemotronDecision } from "@vpalmisano/nemotron-decision-webgpu";

const model = await NemotronDecision.load(
  "https://huggingface.co/vpalmisano/nemotron-decision-webgpu/resolve/main/nemotron-8b-q4/",
  { cacheName: "nemotron-decision-webgpu" }, // keep the weights in Cache Storage
);

const { answers } = await model.decide({
  state: { ticket: "The service is down and none of our users can log in since 9:00." },
  questions: {
    team: {
      type: "choice",
      instructions: "Which team should handle this ticket?",
      criteria: { billing: "Payments and invoices", operations: "Service outages", product: "Feature requests" },
    },
    urgent: { type: "noul", instructions: "Does the ticket need urgent attention?" },
  },
});
// answers.team.choice === "operations", answers.urgent.noul ≈ 0.98 (probability of "true")
```

Requirements: a browser with WebGPU (recent Chrome, Edge or Safari; Deno also works) and a GPU
that can allocate buffers of a few hundred MiB. Expect roughly 4.5 GiB (q4) or 8 GiB (q8) of GPU
memory in use.

## Export details

Produced from the BF16 checkpoint by the exporter in the GitHub repository
(`nemotron-webgpu-export --bits 4|8`).

- **Quantization:** symmetric, per group of 32 input channels, f16 scales, signed two's-complement
  codes packed into `u32` (8 per word for int4, 4 for int8; int3 uses 3 words per group of 32).
  Scales are chosen by a small search that minimizes reconstruction error.
- **GPTQ (`nemotron-8b-q3`):** all decoder-layer projections (QKV, output, gate/up, down) are quantized with GPTQ.
  Each column's rounding error is compensated in the remaining columns using input statistics
  collected by running the BF16 model on about 22k tokens of built-in decision prompts
  (several domains and languages). The evaluation requests are not part of the calibration set.
- **Layout:** Q/K/V projections are concatenated into one matrix; gate and up projections are
  row-interleaved so the SwiGLU is fused into the matmul.
- **Head:** only the `lm_head` rows of the decision label tokens are kept (f32), together with the
  final RMSNorm; the full 131k-token output layer is never needed.
- **Files per variant:** `manifest.json` (architecture, RoPE/YaRN parameters, decision config,
  prompt template pieces, tensor offsets, SHA-256 of every file), `embed-NN.bin` (16,384 rows
  each), `layer-NN.bin` (34 decoder layers), `head.bin`, `tokenizer.json`, `tokenizer_config.json`.
  The format is documented in
  [`docs/FORMAT.md`](https://github.com/vpalmisano/nemotron-decision-webgpu/blob/main/docs/FORMAT.md).

## Evaluation

The WebGPU implementation is checked against a PyTorch reference of the same architecture
(bidirectional Ministral3 backbone, YaRN RoPE, mask-token readout):

- **Kernels:** on the q3 export, WebGPU logits match the PyTorch reference run on the
  same dequantized weights to a relative error of ~5e-6 for every attention layout and for
  batched reads.
- **8B, q4:** WebGPU matches the dequantized-q4 PyTorch reference to within 0.025 probability;
  the remaining difference to BF16 is quantization error (see the table above). On
  86 answers, 1 borderline answer changed its top option compared with BF16.
- **8B, q8:** within 0.026 probability of BF16 on all 86 answers (mean |Δp| 0.003); 2 near-ties
  changed their top option.
- **8B, q3:** WebGPU matches the PyTorch reference run on the same dequantized weights (no
  measurable difference). Against BF16, on 86 answers, the mean |Δp| is 0.040 (q4: 0.034) and
  the worst single answer moved by 0.43 (q4: 0.28). 5 answers changed their top option (q4: 1),
  none of which BF16 was confident about. Without GPTQ, plain rounding is worse even with
  only gate/up at int3 (mean 0.046).

These are spot checks on a handful of requests, not a benchmark-scale evaluation. Validate on
your own data before relying on the quantized models for important decisions.

## Performance

Measured on an Apple M4 Pro (Deno WebGPU), q4, one forward pass:

| Prompt tokens | Time |
|---|---|
| 133 | 1.2 s |
| 417 | 3.3 s |

The q8 variant is about 8% slower. Several questions are answered in one pass: in the default
`state_sees_own_question` layout each question gets its own copy of the state, packed with a
block-diagonal attention mask; `state_sees_no_questions` shares one copy of the state for higher
throughput.

## License

These weights are a quantized derivative of NVIDIA Nemotron 3.5 Decision 8B and are distributed
under the same [OpenMDW License 1.1](./LICENSE); see also [`NOTICE`](./NOTICE). This is an
unofficial conversion and is not affiliated with or endorsed by NVIDIA.
