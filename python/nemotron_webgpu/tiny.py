"""Create a tiny random-weight Nemotron Decision checkpoint for end-to-end runtime tests.

It reuses the real checkpoint's tokenizer, decision config, template, and remote
modeling code, so prompts and token IDs are the real ones and only the backbone is
small. `original_max_position_embeddings` is lowered so the Ministral 3 query scaling
(`llama_4_scaling_beta`) is active at short positions.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

COPY = ["decision.json", "decision_template.jinja", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "modeling_nemotron_decision.py", "decision_attention.py", "decision_utils.py"]


def make_tiny(source: Path, out: Path, *, seed: int = 0, hidden: int = 256, inter: int = 512, layers: int = 2,
              heads: int = 4, kv_heads: int = 2, head_dim: int = 64, original_max_positions: int = 64):
    config = json.loads((source / "config.json").read_text())
    config.update(hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                  num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
                  torch_dtype="float32")
    config["rope_parameters"] = dict(config["rope_parameters"], original_max_position_embeddings=original_max_positions)
    config["max_position_embeddings"] = original_max_positions * int(config["rope_parameters"]["factor"])
    out.mkdir(parents=True, exist_ok=True)
    for name in COPY:
        shutil.copyfile(source / name, out / name)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    g = torch.Generator().manual_seed(seed)
    vocab = config["vocab_size"]

    def rand(*shape, std):
        return torch.randn(*shape, generator=g) * std

    tensors = {
        "model.embed_tokens.weight": rand(vocab, hidden, std=1.0),
        "model.norm.weight": 1 + rand(hidden, std=0.1),
        "lm_head.weight": rand(vocab, hidden, std=hidden ** -0.5),
    }
    for i in range(layers):
        p = f"model.layers.{i}."
        tensors.update({
            p + "input_layernorm.weight": 1 + rand(hidden, std=0.1),
            p + "post_attention_layernorm.weight": 1 + rand(hidden, std=0.1),
            # Large q/k weights give peaked attention, so mask or position bugs change the output.
            p + "self_attn.q_proj.weight": rand(heads * head_dim, hidden, std=2.0 * hidden ** -0.5),
            p + "self_attn.k_proj.weight": rand(kv_heads * head_dim, hidden, std=2.0 * hidden ** -0.5),
            p + "self_attn.v_proj.weight": rand(kv_heads * head_dim, hidden, std=hidden ** -0.5),
            p + "self_attn.o_proj.weight": rand(hidden, heads * head_dim, std=(heads * head_dim) ** -0.5),
            p + "mlp.gate_proj.weight": rand(inter, hidden, std=hidden ** -0.5),
            p + "mlp.up_proj.weight": rand(inter, hidden, std=hidden ** -0.5),
            p + "mlp.down_proj.weight": rand(hidden, inter, std=inter ** -0.5),
        })
    save_file({k: v.contiguous() for k, v in tensors.items()}, out / "model.safetensors")
    print(f"wrote tiny checkpoint to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", required=True, type=Path, help="real checkpoint directory (for tokenizer and code)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    make_tiny(args.source, args.out, seed=args.seed)


if __name__ == "__main__":
    main()
