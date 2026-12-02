
#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen2.5-0.5b/model.safetensors"

SPECS = {
    "input_norm": ("input_layernorm.weight", (896,)),
    "post_norm": (
        "post_attention_layernorm.weight", (896,)
    ),
    "wq": ("self_attn.q_proj.weight", (896, 896)),
    "wk": ("self_attn.k_proj.weight", (128, 896)),
    "wv": ("self_attn.v_proj.weight", (128, 896)),
    "wo": ("self_attn.o_proj.weight", (896, 896)),
    "bq": ("self_attn.q_proj.bias", (896,)),
    "bk": ("self_attn.k_proj.bias", (128,)),
    "bv": ("self_attn.v_proj.bias", (128,)),
    "w_gate": ("mlp.gate_proj.weight", (4864, 896)),
    "w_up": ("mlp.up_proj.weight", (4864, 896)),
    "w_down": ("mlp.down_proj.weight", (896, 4864)),
}


def export_layer(source, layer_id, overwrite=False):
    destination = (
        ROOT / "data" / "qwen2.5-0.5b" / f"layer{layer_id}"
    )
    destination.mkdir(parents=True, exist_ok=True)

    manifest_path = destination / "manifest.json"

    if manifest_path.exists() and not overwrite:
        print(
            f"Layer {layer_id}: SKIP "
            f"(manifest exists; use --overwrite to replace)"
        )
        return

    manifest = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "layer": layer_id,
        "format": "little-endian float32 row-major",
        "weights": {},
    }

    total_bytes = 0

    for name, (suffix, expected_shape) in SPECS.items():
        tensor_key = f"model.layers.{layer_id}.{suffix}"

        try:
            tensor = source.get_tensor(tensor_key)
        except Exception as e:
            raise RuntimeError(
                f"Cannot read {tensor_key}"
            ) from e

        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"{tensor_key}: expected {expected_shape}, "
                f"got {tuple(tensor.shape)}"
            )

        array = (
            tensor.float()
            .contiguous()
            .numpy()
            .astype("<f4", copy=False)
        )

        if not np.isfinite(array).all():
            raise ValueError(
                f"Non-finite values in {tensor_key}"
            )

        output_path = destination / f"{name}.bin"
        array.tofile(output_path)

        expected_bytes = array.size * 4

        if output_path.stat().st_size != expected_bytes:
            raise RuntimeError(
                f"File size mismatch: {output_path}"
            )

        manifest["weights"][name] = {
            "source": tensor_key,
            "shape": list(array.shape),
            "dtype": "float32",
            "file": output_path.name,
            "elements": int(array.size),
            "bytes": expected_bytes,
        }

        total_bytes += expected_bytes

    manifest["total_bytes"] = total_bytes

    # Write manifest last, after all tensor files succeed.
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(
        f"Layer {layer_id:02d}: PASS | "
        f"12 tensors | {total_bytes / 1048576:.2f} MiB"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start", type=int, default=2
    )
    parser.add_argument(
        "--end", type=int, default=24,
        help="Exclusive layer index"
    )
    parser.add_argument(
        "--overwrite", action="store_true"
    )

    args = parser.parse_args()

    if not (0 <= args.start < args.end <= 24):
        parser.error(
            "Required: 0 <= start < end <= 24"
        )

    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)

    with safe_open(
        str(MODEL), framework="pt", device="cpu"
    ) as source:
        for layer_id in range(args.start, args.end):
            export_layer(
                source, layer_id, args.overwrite
            )

    print(
        f"\nExport completed: "
        f"layers {args.start}..{args.end - 1}"
    )


if __name__ == "__main__":
    main()
