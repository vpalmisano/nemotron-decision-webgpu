"""Run the official PyTorch implementation and record reference outputs for the TS tests.

    nemotron-webgpu-golden --model CKPT --requests ../test/requests.json --out golden.json \
        [--dequantized-from EXPORT_DIR] [--device mps] [--dtype float32]

For every request and attention layout it records the prepared token IDs, positions,
readout marks, candidate token IDs, the raw (untempered) option logits, and the decoded
answers. With `--dequantized-from`, the checkpoint's weights are first replaced by the
dequantized weights of an export, so the comparison isolates the WebGPU kernels from
quantization error.

By default it uses `reference.py` (Transformers' built-in Ministral 3 layers, no remote
code). `--official` instead loads the checkpoint's own modeling code
(`trust_remote_code=True`), as the model card instructs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .quant import unpack_codes

LAYOUTS = ("state_sees_own_question", "state_sees_no_questions", "state_sees_all_questions")


def _read(export: Path, manifest: dict, name: str) -> np.ndarray:
    t = manifest["tensors"][name]
    with open(export / t["file"], "rb") as f:
        f.seek(t["offset"])
        data = f.read(t["byteLength"])
    return np.frombuffer(data, dtype={"f32": "<f4", "f16": "<f2"}.get(t["dtype"], "<u4"))


def load_dequantized(export: Path, manifest: dict, name: str) -> torch.Tensor:
    t = manifest["tensors"][f"{name}.q"]
    n, k = t["shape"]
    bits = int(t["dtype"][1:])
    group = manifest["quantization"]["groupSize"]
    codes = unpack_codes(_read(export, manifest, f"{name}.q"), n, k, bits)
    scales = _read(export, manifest, f"{name}.s")[: n * k // group].astype(np.float32).reshape(n, k // group)
    w = codes.reshape(n, k // group, group).astype(np.float32) * scales[..., None]
    return torch.from_numpy(w.reshape(n, k))


@torch.no_grad()
def apply_export_weights(model, export: Path):
    manifest = json.loads((export / "manifest.json").read_text())
    cfg = manifest["model"]
    inner = model.model
    emb = torch.cat([load_dequantized(export, manifest, c["tensor"]) for c in manifest["embedding"]["chunks"]])
    inner.embed_tokens.weight.copy_(emb)
    q_rows = cfg["numHeads"] * cfg["headDim"]
    kv_rows = cfg["numKvHeads"] * cfg["headDim"]
    for i, layer in enumerate(inner.layers):
        qkv = load_dequantized(export, manifest, f"layers.{i}.qkv")
        attn = layer.self_attn
        attn.q_proj.weight.copy_(qkv[:q_rows])
        attn.k_proj.weight.copy_(qkv[q_rows:q_rows + kv_rows])
        attn.v_proj.weight.copy_(qkv[q_rows + kv_rows:])
        attn.o_proj.weight.copy_(load_dequantized(export, manifest, f"layers.{i}.o"))
        gate_up = load_dequantized(export, manifest, f"layers.{i}.gate_up").reshape(-1, 2, cfg["hiddenSize"])
        layer.mlp.gate_proj.weight.copy_(gate_up[:, 0])
        layer.mlp.up_proj.weight.copy_(gate_up[:, 1])
        layer.mlp.down_proj.weight.copy_(load_dequantized(export, manifest, f"layers.{i}.down"))


def _jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _official_cases(args, requests, layouts):
    """The checkpoint's own code path. Runs remote code from the checkpoint directory."""
    from transformers import AutoModel, AutoTokenizer

    dtype = getattr(torch, args.dtype)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype=dtype, attn_implementation="eager")
    if args.dequantized_from:
        model.to(torch.float32)
        apply_export_weights(model, args.dequantized_from)
        model.to(dtype)
    model.to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    for index, request in enumerate(requests):
        for layout in layouts:
            reads, answers = [], {}
            for batch in model.prepare_decisions(request, tokenizer=tokenizer, decision_attention_layout=layout):
                inputs = batch.model_inputs
                raw = model(**inputs)
                scores = [s.float().cpu() for s in raw.split([len(c) for c in inputs["candidate_ids"]])]
                answers.update(model.decode_decision(model.decide(**inputs), batch.questions))
                reads.append(dict(
                    input_ids=inputs["input_ids"][0], position_ids=inputs["position_ids"][0], marks=inputs["marks"],
                    candidate_ids=inputs["candidate_ids"], question_type_ids=inputs["question_type_ids"],
                    scores=scores, questions=[q["name"] for q in batch.questions],
                ))
            yield dict(request_index=index, layout=layout, reads=reads, answers=answers)


def _reference_cases(args, requests, layouts):
    from .reference import Preparer, ReferenceModel, answer

    root = Path(args.model)
    weights = (lambda m: apply_export_weights(_Wrap(m), args.dequantized_from)) if args.dequantized_from else None
    model = ReferenceModel(root, dtype=getattr(torch, args.dtype), device=args.device, weights=weights)
    prep = Preparer(root)
    temperature = prep.decision.get("temperature", {})
    for index, request in enumerate(requests):
        for layout in layouts:
            reads, answers = [], {}
            for read in prep.prepare(request, layout):
                scores = model.scores(read)
                for q, s in zip(read.questions, scores):
                    probs = (s / float(temperature.get(q["type"], 1.0))).softmax(-1).tolist()
                    answers[q["name"]] = answer(q, probs)
                reads.append(dict(
                    input_ids=read.input_ids, position_ids=read.position_ids, marks=read.marks,
                    candidate_ids=read.candidate_ids, question_type_ids=read.question_type_ids,
                    scores=scores, questions=[q["name"] for q in read.questions],
                ))
            yield dict(request_index=index, layout=layout, reads=reads, answers=answers)


class _Wrap:
    """Present a bare Ministral3Model with the `.model` attribute apply_export_weights expects."""

    def __init__(self, model):
        self.model = model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dequantized-from", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--layouts", default=",".join(LAYOUTS))
    parser.add_argument("--official", action="store_true",
                        help="use the checkpoint's remote code (trust_remote_code=True) instead of the built-in reference")
    args = parser.parse_args(argv)

    requests = json.loads(args.requests.read_text())
    layouts = args.layouts.split(",")
    cases = []
    for case in (_official_cases if args.official else _reference_cases)(args, requests, layouts):
        cases.append(case)
        print(f"request {case['request_index']} {case['layout']}: {json.dumps(_jsonable(case['answers']))[:160]}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_jsonable(dict(
        model=str(args.model), implementation="official" if args.official else "reference",
        dequantized_from=str(args.dequantized_from or ""), dtype=args.dtype, cases=cases))))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
