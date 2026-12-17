# nemotron-decision-webgpu

[GitHub](https://github.com/vpalmisano/nemotron-decision-webgpu/) | [Hugging Face](https://huggingface.co/vpalmisano/nemotron-decision-webgpu/) | [Demo](https://vpalmisano.github.io/nemotron-decision-webgpu/)

Run [NVIDIA Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) in the browser with WebGPU.

Nemotron 3.5 Decision is a Ministral 3 8B transformer with **bidirectional** attention.
It answers `choice`, `noul` (yes/no), and `score` questions about a `state` in **one
forward pass per read**. There is no token generation and no KV cache. That makes it a
good fit for a compact, hand-written WebGPU runtime.

- `python/`: exports the Hugging Face checkpoint to a WebGPU-friendly format (int4 or
  int8 weights) and produces PyTorch reference outputs for the tests.
- `src/`: a TypeScript library with no runtime dependencies:
  - a byte-level BPE tokenizer
  - a prompt builder that reproduces the checkpoint's `prepare_decisions`
  - WGSL kernels
  - the System One API: `decide(request)`

## Quick start

### 1. Export the model

```bash
cd python
uv sync
uv run nemotron-webgpu-export \
  --model nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --out ../models/nemotron-8b-q4 --bits 4

uv run nemotron-webgpu-export \
  --model nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --out ../models/nemotron-8b-q8 --bits 8

# Under 3.5 GiB: int3 MLP (gate/up, down) + int4 attention, GPTQ-calibrated (runs the BF16 model, ~22 min on MPS)
uv run nemotron-webgpu-export \
  --model nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --out ../models/nemotron-8b-q3 --bits 4 --tensor-bits gate_up=3,down=3 --gptq qkv,o,gate_up,down --device mps
```

`--model` accepts a Hub id or a local directory. `--device mps|cuda` speeds up
quantization. The export reads the safetensors directly and does not run the
checkpoint's remote code. `--tensor-bits` sets the width per tensor kind (`qkv`, `o`,
`gate_up`, `down`; 3, 4 or 8 bits). `--gptq` quantizes the listed kinds with GPTQ, using
input statistics from running the BF16 model over built-in decision prompts (or
`--calibration requests.json`).

| Export | Size | Max \|Δp\| vs BF16 (test set) | 133 / 417-token read on M4 Pro |
| --- | --- | --- | --- |
| q4 | 4.2 GiB | 0.28 on ambiguous questions; ≤ 0.003 on confident ones | 1.2 s / 3.2 s |
| q8 | 7.9 GiB | 0.013 | 1.3 s / 3.5 s |
| q3 (mixed, GPTQ) | 3.5 GiB | 0.36 on ambiguous questions | 1.2 s / 3.2 s |

On 86 answers (`test/requests.json` and the held-out `test/eval-requests.json`), the mean
\|Δp\| vs BF16 is 0.034 for q4 and 0.041 for q3 (3.47 GiB: int3 MLP, int4 attention). Top
answers changed on 2 and 6 questions, respectively, all of them ambiguous or near-ties in BF16
too. Without GPTQ, plain rounding is worse even when only gate/up is int3 (mean 0.046).

### 2. Use it

```ts
import { NemotronDecision } from "@vpalmisano/nemotron-decision-webgpu";

const model = await NemotronDecision.load("https://huggingface.co/vpalmisano/nemotron-decision-webgpu/resolve/main/nemotron-8b-q4/", {
  cacheName: "nemotron",                       // optional: keep files in Cache Storage
  onProgress: ({ loadedBytes, totalBytes }) => console.log(loadedBytes / totalBytes),
});

const { answers, usage } = await model.decide({
  state: { ticket: "The service is down." },
  questions: {
    team: { type: "choice", instructions: "Which team should handle this ticket?",
            criteria: { billing: "Payments and invoices", operations: "Service outages" } },
    urgent: { type: "noul", instructions: "Does the ticket need urgent attention?" },
    severity: { type: "score", instructions: "How severe is the service impact?",
                criteria: ["Low impact", "Degraded service", "Service unavailable"] },
  },
});
// answers.team.choice === "operations", answers.urgent.noul ≈ 0.98, answers.severity.score ≈ 2.0
```

Options for `decide(request, options)`:

- `layout`:
  - `"state_sees_own_question"` (default, accuracy mode): one read per question.
  - `"state_sees_no_questions"` (throughput mode): all questions share one copy of the state.
  - `"state_sees_all_questions"`
- `maxBatchTokens` (default 2048): independent reads are packed into one GPU pass with a
  block-diagonal attention mask. This gives the same results as running them one by one,
  with better GPU utilization.

Options for `NemotronDecision.load(source, options)` include `onProgress`, `cacheName`,
and `device`.

Lower-level APIs: `model.prepare(request, layout)` returns token IDs, positions and marks.
`model.score(reads)` returns raw option logits. `Tokenizer`, `PromptBuilder`, and
`DecisionRuntime` are also exported.

### Browser demo

`index.html` is a demo page with request presets, probability bars, timings, and
Cache Storage for the weights.

```bash
make export-q4   # writes models/nemotron-8b-q4/, which the page loads by default
make demo        # bundles demo/main.ts and serves the repo root on http://localhost:8000/
```

Pick an export from the model dropdown (8B int4/int8, or a custom URL).
You can also preselect one with `?model=<url>`, for example
`?model=./models/nemotron-8b-q8/` or a CDN URL.

## How it works

- **Kernels** (`src/gpu/kernels.ts`), all computing in f32:
  - tiled matmul with on-the-fly int4/int8 dequantization (32×128 tile, 128 threads), with
    residual-add and fused SwiGLU epilogues
  - flash-style attention with online softmax and per-token `group << 16 | segment` tags
    that implement all three layouts and block-diagonal batching
  - RoPE with YaRN tables and Ministral 3 query scaling, precomputed on the CPU
  - RMSNorm
- **Head**: only the readout rows go through the final norm, and only the `lm_head` rows
  of the label tokens (`A`, `B`, …) are exported. This saves a 131072×4096 matmul.
- **Limits**: about 10 KB of workgroup memory for the matmul (fits the WebGPU default).
  Attention uses 16 query rows per workgroup when 32 KB of workgroup memory is available,
  8 otherwise. Each tensor gets its own buffer; the largest is the fused gate/up projection
  (56 MiB for q4, 112 MiB for q8), within WebGPU's default 128 MiB storage binding limit.

See `docs/FORMAT.md` for the export format.

## Fidelity notes

- Tokenization and prompts match Transformers token for token, including
  `sanitize_control_tokens`: control tokens inside the request are encoded as text. This
  is verified against the Python token IDs.
- Requests are serialized like Python's `json.dumps(ensure_ascii=False)`. JavaScript
  cannot reproduce two cases:
  - Integral floats print as ints (`2`, where Python prints `2.0`).
  - Integer-like object keys are ordered first.

## Development

```bash
npm install
make fixtures   # tiny random-weight model + PyTorch reference outputs (needs the checkpoint for its tokenizer)
npm test        # tokenizer, JSON, and prompt parity (Node)
make test-gpu   # kernel unit tests + end-to-end logits vs PyTorch (Deno, native WebGPU)
make bench      # real 8B model: BF16 PyTorch reference vs WebGPU
```

The reference (`python/nemotron_webgpu/reference.py`) uses Transformers' built-in
`Ministral3Model` with an explicit attention mask and does not run remote code.
`nemotron-webgpu-golden --official` uses the checkpoint's own code
(`trust_remote_code=True`) instead.

## License

The code is Apache-2.0. The model weights are under the
[OpenMDW License 1.1](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16).
