# Checkpoint directory (download with: `hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --local-dir ~/models/nemotron-3.5-decision-8b-bf16`)
CKPT ?= $(HOME)/models/nemotron-3.5-decision-8b-bf16
DEVICE ?= auto
PY = cd python && uv run
GEN = test/fixtures/generated

.PHONY: export-q3 export-q4 export-q8 fixtures test test-gpu bench build demo pages

# Mixed: int3 MLP (gate/up, down), int4 attention, all GPTQ-calibrated on the built-in decision prompts; 3.47 GiB.
export-q3:
	$(PY) nemotron-webgpu-export --model $(CKPT) --out ../models/nemotron-8b-q3 --bits 4 --tensor-bits gate_up=3,down=3 --gptq qkv,o,gate_up,down --device $(DEVICE)

export-q4:
	$(PY) nemotron-webgpu-export --model $(CKPT) --out ../models/nemotron-8b-q4 --bits 4

export-q8:
	$(PY) nemotron-webgpu-export --model $(CKPT) --out ../models/nemotron-8b-q8 --bits 8

# PyTorch reference outputs for the tests, on the dequantized weights of the q3 export
# (needs the checkpoint and `make export-q3`; loads the 8B model in float32, about 32 GB).
fixtures:
	$(PY) nemotron-webgpu-golden --model $(CKPT) --requests ../test/requests.json --out ../$(GEN)/nemotron-8b-q3-dequant.golden.json --dequantized-from ../models/nemotron-8b-q3
	$(PY) python tools/tokenizer_fixture.py $(CKPT) ../$(GEN)/tokenizer.json

test:
	npm test

test-gpu:
	deno test --allow-read --allow-env test/gpu/

# Real-model accuracy check: BF16 PyTorch reference vs the WebGPU export.
bench:
	$(PY) nemotron-webgpu-golden --model $(CKPT) --requests ../test/requests.json --out ../$(GEN)/nemotron-8b-bf16.golden.json --device mps --dtype bfloat16 --layouts state_sees_own_question,state_sees_no_questions
	BENCH_OUT=/tmp/nemotron-webgpu-bench.json deno run --allow-read --allow-env --allow-write bench/run.ts models/nemotron-8b-q4
	python3 python/tools/compare.py /tmp/nemotron-webgpu-bench.json $(GEN)/nemotron-8b-bf16.golden.json

build:
	npm run build


# Serves the repo root on http://localhost:8000/. index.html loads ./models/nemotron-8b-q4/
# (use ?model=<url> in the page for another export, e.g. ./models/nemotron-8b-q8/).
demo:
	npx esbuild demo/main.ts --bundle --format=esm --outfile=demo/main.js --servedir=. --serve=8000

# Static demo site for GitHub Pages in _site/, loading the exports from Hugging Face.
MODEL_BASE ?= https://huggingface.co/vpalmisano/nemotron-decision-webgpu/resolve/main/
pages:
	rm -rf _site && mkdir -p _site/demo
	npx esbuild demo/main.ts --bundle --format=esm --minify --outfile=_site/demo/main.js --define:MODEL_BASE='"$(MODEL_BASE)"'
	cp index.html _site/
	touch _site/.nojekyll
