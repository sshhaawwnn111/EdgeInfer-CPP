
from pathlib import Path
import json
import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen2.5-0.5b/model.safetensors"
OUT = ROOT / "data/qwen2.5-0.5b/layer1"
OUT.mkdir(parents=True, exist_ok=True)

prefix = "model.layers.1."

names = {
    "input_norm": "input_layernorm.weight",
    "post_norm": "post_attention_layernorm.weight",
    "wq": "self_attn.q_proj.weight",
    "wk": "self_attn.k_proj.weight",
    "wv": "self_attn.v_proj.weight",
    "wo": "self_attn.o_proj.weight",
    "bq": "self_attn.q_proj.bias",
    "bk": "self_attn.k_proj.bias",
    "bv": "self_attn.v_proj.bias",
    "w_gate": "mlp.gate_proj.weight",
    "w_up": "mlp.up_proj.weight",
    "w_down": "mlp.down_proj.weight",
}

expected_shapes = {
    "input_norm": [896],
    "post_norm": [896],
    "wq": [896, 896],
    "wk": [128, 896],
    "wv": [128, 896],
    "wo": [896, 896],
    "bq": [896],
    "bk": [128],
    "bv": [128],
    "w_gate": [4864, 896],
    "w_up": [4864, 896],
    "w_down": [896, 4864],
}

manifest = {}

with safe_open(str(MODEL), framework="pt", device="cpu") as f:
    available = set(f.keys())

    for name, suffix in names.items():
        key = prefix + suffix

        if key not in available:
            raise KeyError(f"Missing model tensor: {key}")

        tensor = f.get_tensor(key).float().contiguous()
        shape = list(tensor.shape)

        if shape != expected_shapes[name]:
            raise ValueError(
                f"{name}: expected {expected_shapes[name]}, "
                f"got {shape}"
            )

        array = tensor.numpy().astype("<f4", copy=False)
        filename = name + ".bin"
        array.tofile(OUT / filename)

        manifest[name] = {
            "source": key,
            "file": filename,
            "shape": shape,
            "dtype": "float32",
            "elements": int(array.size),
        }

        print(f"{name:12s} {shape}")

manifest["model"] = "Qwen/Qwen2.5-0.5B-Instruct"
manifest["layer"] = 1

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)

print("\nLayer 1 export: ALL PASS")
