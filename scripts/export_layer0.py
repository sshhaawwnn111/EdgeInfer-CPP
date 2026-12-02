
from pathlib import Path
import json
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen2.5-0.5b/model.safetensors"
OUT = ROOT / "data/qwen2.5-0.5b/layer0"
OUT.mkdir(parents=True, exist_ok=True)

# Matching DecoderWeights field names
weights = {
    "input_norm": "model.layers.0.input_layernorm.weight",
    "post_norm": "model.layers.0.post_attention_layernorm.weight",
    "wq": "model.layers.0.self_attn.q_proj.weight",
    "wk": "model.layers.0.self_attn.k_proj.weight",
    "wv": "model.layers.0.self_attn.v_proj.weight",
    "wo": "model.layers.0.self_attn.o_proj.weight",
    "bq": "model.layers.0.self_attn.q_proj.bias",
    "bk": "model.layers.0.self_attn.k_proj.bias",
    "bv": "model.layers.0.self_attn.v_proj.bias",
    "w_gate": "model.layers.0.mlp.gate_proj.weight",
    "w_up": "model.layers.0.mlp.up_proj.weight",
    "w_down": "model.layers.0.mlp.down_proj.weight",
}

manifest = {}

with safe_open(str(MODEL), framework="pt", device="cpu") as f:
    for name, tensor_name in weights.items():
        if tensor_name not in f.keys():
            raise KeyError(f"Missing tensor: {tensor_name}")

        t = f.get_tensor(tensor_name).float().contiguous() # FP32, contiguous memory
        array = t.numpy().astype("<f4", copy=False)

        filename = name + ".bin"
        array.tofile(OUT / filename)

        manifest[name] = {
            "source": tensor_name,
            "file": filename,
            "shape": list(array.shape),
            "dtype": "float32",
            "elements": int(array.size),
        }

        print(f"{name:12s} {list(array.shape)}")

    # Use real token embeddings as Layer 0 inputs.
    token_ids = [40, 100, 1000, 2000, 3000]
    embedding = f.get_tensor(
        "model.embed_tokens.weight"
    )

    for pos, token_id in enumerate(token_ids):
        x = (
            embedding[token_id]
            .float()
            .contiguous()
            .numpy()
            .astype("<f4", copy=False)
        )
        x.tofile(OUT / f"input_{pos}.bin")

manifest["input_tokens"] = token_ids
manifest["model"] = "Qwen/Qwen2.5-0.5B-Instruct"
manifest["layer"] = 0

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("\nExport complete:", OUT)
