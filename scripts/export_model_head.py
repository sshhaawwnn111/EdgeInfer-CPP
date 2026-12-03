
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    default="models/qwen2.5-0.5b/model.safetensors"
)
parser.add_argument(
    "--out",
    default="data/qwen2.5-0.5b/model_head_data"
)
args = parser.parse_args()

model_path = Path(args.model)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

specs = {
    "final_norm": (
        "model.norm.weight", (896,)
    ),
    "embedding": (
        "model.embed_tokens.weight", (151936, 896)
    ),
}

manifest = {}

with safe_open(
    str(model_path), framework="pt", device="cpu"
) as f:
    available = set(f.keys())

    for name, (key, expected) in specs.items():
        if key not in available:
            raise KeyError(f"Missing tensor: {key}")

        tensor = f.get_tensor(key)
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"{key}: expected {expected}, "
                f"got {tuple(tensor.shape)}"
            )

        array = (
            tensor.float().contiguous().numpy()
            .astype("<f4", copy=False)
        )

        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite {key}")

        path = out / f"{name}.bin"
        array.tofile(path)

        expected_bytes = array.size * 4
        if path.stat().st_size != expected_bytes:
            raise RuntimeError("File size mismatch")

        manifest[name] = {
            "source": key,
            "shape": list(array.shape),
            "dtype": "float32",
            "file": path.name,
            "bytes": expected_bytes,
        }

        print(
            f"{name}: shape={array.shape} "
            f"bytes={expected_bytes} PASS"
        )

    # This model is expected to tie its output head
    # to the token embedding matrix.
    if "lm_head.weight" in available:
        other = f.get_tensor(
            "lm_head.weight"
        ).float().contiguous()

        embedding = f.get_tensor(
            "model.embed_tokens.weight"
        ).float().contiguous()

        if not np.array_equal(
            other.numpy(), embedding.numpy()
        ):
            raise RuntimeError(
                "lm_head differs from embedding"
            )

(out / "manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("\nModel head export: ALL PASS")
