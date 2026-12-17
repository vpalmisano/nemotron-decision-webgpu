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

## Requirements

- **Library and demo**: a browser with WebGPU (or Deno), and enough GPU memory for the
  export you load (about its size on disk: 3.5, 4.2 or 7.9 GiB).
- **Export and reference outputs**: [uv](https://docs.astral.sh/uv/) and the BF16
  checkpoint (about 16 GiB). The Makefile reads it from `CKPT`
  (default `~/models/nemotron-3.5-decision-8b-bf16`):

  ```bash
  huggingface-cli download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
    --local-dir ~/models/nemotron-3.5-decision-8b-bf16
  ```

- **GPU tests and benchmark**: [Deno](https://deno.com/).

## Quick start

Prebuilt exports are on [Hugging Face](https://huggingface.co/vpalmisano/nemotron-decision-webgpu/),
so you can skip step 1 and load them directly.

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
  --out ../models/nemotron-8b-q3 --bits 4 --tensor-bits gate_up=3,down=3 --gptq qkv,o,gate_up,down --device auto
```

`--model` accepts a Hub id or a local directory. `--device auto` selects CUDA,
then MPS, then CPU, so the q3 export works on Linux and Apple Silicon. Set
`DEVICE=cuda`, `DEVICE=mps`, or `DEVICE=cpu` to override the selection for
`make export-q3`. The `make export-q3|q4|q8` targets run the same commands on `CKPT`. The
export reads the safetensors directly and does not run the checkpoint's remote code. `--tensor-bits` sets the width per tensor kind (`qkv`, `o`,
`gate_up`, `down`; 3, 4 or 8 bits). `--gptq` quantizes the listed kinds with GPTQ, using
input statistics from running the BF16 model over built-in decision prompts (or
`--calibration requests.json`).

| Export | Size | Max \|Δp\| vs BF16 (86 answers) | 133 / 417-token read on M4 Pro |
| --- | --- | --- | --- |
| q3 (mixed, GPTQ) | 3.5 GiB | 0.43 on ambiguous questions; < 0.01 on confident ones | 1.2 s / 3.4 s |
| q4 | 4.2 GiB | 0.28 on ambiguous questions; < 0.01 on confident ones | 1.2 s / 3.3 s |
| q8 | 7.9 GiB | 0.026 | 1.3 s / 3.8 s |

On 86 answers (`test/requests.json` and the held-out `test/eval-requests.json`), the mean
\|Δp\| vs BF16 is 0.003 for q8, 0.034 for q4 and 0.040 for q3. "Confident" means BF16 gives
its top answer at least 0.99. Top answers changed on 2 (q8), 1 (q4) and 5 (q3) answers, none of
which BF16 was confident about; both q8 changes are near-ties. Without GPTQ,
plain rounding is worse even when only gate/up is int3 (mean 0.046).

### 2. Use it

```bash
npm install @vpalmisano/nemotron-decision-webgpu
```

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
// answers.team    → { type: "choice", choice: "operations", confidence, probabilities }
// answers.urgent  → { type: "noul", noul: 0.98 }
// answers.severity → { type: "score", score: 2.0, legend, confidence, probabilities }

const team = answers.team;
if (team.type === "choice") console.log(team.choice); // narrow the union before reading fields
```

Options for `decide(request, options)`:

- `layout`:
  - `"state_sees_own_question"` (default, accuracy mode): one read per question.
  - `"state_sees_no_questions"` (throughput mode): all questions share one copy of the state.
  - `"state_sees_all_questions"`
- `maxBatchTokens` (default 2048): independent reads are packed into one GPU pass with a
  block-diagonal attention mask. This gives the same results as running them one by one,
  with better GPU utilization.

Options for `NemotronDecision.load(source, options)`:

- `onProgress`: called with `{ file, loadedBytes, totalBytes }` while weights load.
- `cacheName`: keep downloaded files in Cache Storage under this name (browsers only).
- `device` / `powerPreference`: use an existing `GPUDevice`, or hint which adapter to request.
- `mlpChunkRows` (default 1024): rows per MLP chunk; lower it to shrink the intermediate
  activation buffer.
- `fetch` / `init`: custom fetch function and `RequestInit` (e.g. auth headers).

`source` can also be a custom `ModelSource` instead of a URL.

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

Pick an export from the model dropdown (8B int3/int4 mixed, int4, int8, or a custom URL).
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
make fixtures   # PyTorch reference outputs for the q3 export (needs the checkpoint and `make export-q3`; ~32 GB RAM)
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
