"""Dump intermediate activations of the reference model for one read (debugging aid)."""
import json, sys
from pathlib import Path
import numpy as np, torch
from nemotron_webgpu.reference import Preparer, ReferenceModel, attention_mask
from nemotron_webgpu.golden import apply_export_weights, _Wrap

ckpt, export, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
req = json.loads(Path("../test/requests.json").read_text())[0]
model = ReferenceModel(ckpt, weights=lambda m: apply_export_weights(_Wrap(m), export))
read = Preparer(ckpt).prepare(req, "state_sees_own_question")[0]
m = model.model
cap = {}
last = m.layers[0]
last.self_attn.q_proj.register_forward_hook(lambda mod, i, o: cap.__setitem__("xn_in", i[0][0].clone()))
last.self_attn.o_proj.register_forward_hook(lambda mod, i, o: cap.__setitem__("attn", i[0][0].clone()))
with torch.no_grad():
    ids = torch.tensor([read.input_ids]); pos = torch.tensor([read.position_ids])
    h = m.embed_tokens(ids); cap["embed"] = h[0].clone()
    rope = m.rotary_emb(h, position_ids=pos)
    mask = attention_mask(read)
    for i, layer in enumerate(m.layers):
        h = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=rope)
        cap[f"x{i}"] = h[0].clone()
np.savez(out, **{k: v.numpy() for k, v in cap.items()}, ids=np.array(read.input_ids))
print({k: tuple(v.shape) for k, v in cap.items()})
