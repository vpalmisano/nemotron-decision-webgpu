"""Reference Nemotron Decision inference without the checkpoint's remote code.

The backbone math (embeddings, YaRN RoPE, Ministral 3 query scaling, attention, MLP,
RMSNorm) comes from the `Ministral3Model` that ships with Transformers. Bidirectional
and packed attention are applied by calling its decoder layers with an explicit additive
mask. Request preparation mirrors the checkpoint's `decision_utils.prepare_decisions`:
the same template call, `sanitize_control_tokens=True`, label tokens, positions, and
marks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .export import Checkpoint

QUESTION_TYPES = ("noul", "choice", "score")  # transformers.decision Question.questions_types order


@dataclass
class Read:
    input_ids: list[int]
    position_ids: list[int]
    marks: list[int]
    candidate_ids: list[list[int]]
    question_type_ids: list[int]
    layout: str
    state_length: int | None
    questions: list[dict]


def _questions(request: dict, decision: dict) -> list[dict]:
    labels = decision["labels"]
    out = []
    for name, q in request["questions"].items():
        kind = q["type"]
        criteria = q.get("criteria")
        if kind == "noul":
            options = decision.get("noul_options", ["false", "true"])
            descriptions = [(criteria or {}).get("false", "No, the condition does not hold."),
                            (criteria or {}).get("true", "Yes, the condition holds.")]
        elif kind == "choice":
            options, descriptions = list(criteria), list(criteria.values())
        else:
            options, descriptions = [str(i) for i in range(len(criteria))], list(criteria)
        out.append(dict(name=name, type=kind, instructions=q["instructions"], options=options,
                        descriptions=descriptions, labels=labels[kind][: len(options)]))
    return out


class Preparer:
    def __init__(self, root: Path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(root)  # tokenizer.json only, no remote code
        self.template = (root / "decision_template.jinja").read_text()
        self.decision = json.loads((root / "decision.json").read_text())

    def render(self, content: str, part: str) -> list[int]:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}], chat_template=self.template, decision_content=content,
            decision_part=part, sanitize_control_tokens=True, tokenize=True, return_dict=False,
            add_generation_prompt=False,
        )

    def label_ids(self, labels: list[str]) -> list[int]:
        ids = self.tokenizer(list(labels), add_special_tokens=False)["input_ids"]
        assert all(len(t) == 1 for t in ids)
        return [t[0] for t in ids]

    def prepare(self, request: dict, layout: str) -> list[Read]:
        questions = _questions(request, self.decision)
        separator = self.decision.get("state_end_token_id")
        readout = self.decision.get("readout_token_id", 100)
        state_ids = []
        if separator is not None:
            state = json.dumps({"state": request["state"]}, ensure_ascii=False)[:-1]
            state_ids = self.render(state, "state") + [separator]
        prompts, candidates = [], []
        for q in questions:
            options = [dict(code=c, label=l, meaning=m) for c, l, m in zip(q["labels"], q["options"], q["descriptions"])]
            fields = dict(question=q["instructions"], options=options)
            if separator is None:
                ids = self.render(json.dumps(dict(state=request["state"], **fields), ensure_ascii=False), "full")
            else:
                ids = self.render(", " + json.dumps(fields, ensure_ascii=False)[1:], "question")
            assert ids[-1] == readout and ids.count(readout) == 1
            prompts.append(ids)
            candidates.append(self.label_ids(q["labels"]))
        kinds = [QUESTION_TYPES.index(q["type"]) for q in questions]
        if layout == "state_sees_own_question":
            return [Read(state_ids + p, list(range(len(state_ids) + len(p))), [len(state_ids) + len(p)], [c], [k],
                         layout, None, [q]) for p, c, k, q in zip(prompts, candidates, kinds, questions)]
        n = len(state_ids)
        ids, positions, marks = list(state_ids), list(range(n)), []
        for p in prompts:
            ids += p
            positions += range(n, n + len(p))
            marks.append(len(ids))
        return [Read(ids, positions, marks, candidates, kinds, layout, n, questions)]


def attention_mask(read: Read, dtype=torch.float32) -> torch.Tensor:
    size = len(read.input_ids)
    allowed = torch.zeros(size, size, dtype=torch.bool)
    if read.layout == "state_sees_own_question" or (read.layout == "state_sees_all_questions" and len(read.marks) == 1):
        allowed[:] = True
    else:
        s = read.state_length
        allowed[:, :s] = True
        if read.layout == "state_sees_all_questions":
            allowed[:s, :] = True
        start = s
        for end in read.marks:
            allowed[start:end, start:end] = True
            start = end
    mask = torch.zeros(size, size, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)
    return mask[None, None]


class ReferenceModel:
    def __init__(self, root: Path, dtype=torch.float32, device="cpu", weights=None):
        from transformers import AutoConfig
        from transformers.models.ministral3.modeling_ministral3 import Ministral3Model

        from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding

        config = AutoConfig.from_pretrained(root)
        config._attn_implementation = "eager"
        # Build on the meta device and assign the checkpoint tensors, so an 8B model
        # never materializes a randomly initialized float32 copy.
        with torch.device("meta"):
            self.model = Ministral3Model(config)
        ckpt = Checkpoint(root)
        state = {k.removeprefix("model."): ckpt.get(k).to(dtype) for k in ckpt.weight_map if k.startswith("model.")}
        self.model.load_state_dict(state, assign=True, strict=True)
        self.model.rotary_emb = Ministral3RotaryEmbedding(config)  # non-persistent buffers
        self.lm_head = ckpt.get("lm_head.weight").to(torch.float32)
        if weights is not None:
            weights(self.model)
        self.model.to(device=device, dtype=dtype).eval()
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def scores(self, read: Read) -> list[torch.Tensor]:
        m = self.model
        ids = torch.tensor([read.input_ids], device=self.device)
        pos = torch.tensor([read.position_ids], device=self.device)
        hidden = m.embed_tokens(ids)
        rope = m.rotary_emb(hidden, position_ids=pos)
        mask = attention_mask(read, self.dtype).to(self.device)
        for layer in m.layers:
            hidden = layer(hidden, attention_mask=mask, position_ids=pos, position_embeddings=rope)
        hidden = m.norm(hidden)
        rows = hidden[0, torch.tensor(read.marks, device=self.device) - 1].float().cpu()
        logits = rows @ self.lm_head.T
        return [row[c] for row, c in zip(logits, read.candidate_ids)]


def answer(question: dict, probabilities: list[float]) -> dict:
    """transformers.decision Question.answer."""
    by_option, n = dict(zip(question["options"], probabilities)), len(probabilities)
    if question["type"] == "noul":
        return {"type": "noul", "noul": by_option["true"]}
    best = max(by_option, key=by_option.get)
    if question["type"] == "choice":
        conf = 1.0 if n == 1 else max(0.0, (by_option[best] - 1 / n) / (1 - 1 / n))
        return {"type": "choice", "choice": best, "confidence": conf, "probabilities": by_option}
    distance = sum(p * abs(level - int(best)) for level, p in enumerate(probabilities))
    uniform = sum(abs(level - (n - 1) / 2) for level in range(n)) / n
    conf = 1.0 if n == 1 else max(0.0, 1 - distance / uniform)
    return {"type": "score", "score": sum(level * p for level, p in enumerate(probabilities)),
            "legend": dict(zip(question["options"], question["descriptions"])), "confidence": conf,
            "probabilities": by_option}
