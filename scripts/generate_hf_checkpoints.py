
#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/qwen2.5-0.5b"
INPUT_DIR = ROOT / "data/qwen2.5-0.5b/layer0"

H = 896
TOKENS = 5
CHECKPOINT_LAYERS = (3, 7, 23)

torch.set_num_threads(1)

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)

inputs = []

for pos in range(TOKENS):
    array = np.fromfile(
        INPUT_DIR / f"input_{pos}.bin",
        dtype="<f4",
    )

    if array.size != H or not np.isfinite(array).all():
        raise ValueError(f"Invalid input_{pos}")

    inputs.append(array.copy())

embeddings = torch.from_numpy(
    np.stack(inputs)
).unsqueeze(0).float()

# Keep the same FP32/eager configuration
# as our successful Day 17 reference.
model = AutoModelForCausalLM.from_pretrained(
    str(MODEL),
    torch_dtype=torch.float32,
    attn_implementation="eager",
    local_files_only=True,
).eval().cpu()

if len(model.model.layers) != 24:
    raise RuntimeError("Expected 24 decoder layers")

captured = {}
hooks = []


class StopAfterLastCheckpoint(Exception):
    pass


def make_hook(index):
    def hook(module, args, output):
        hidden = (
            output[0]
            if isinstance(output, tuple)
            else output
        )

        if hidden.shape != (1, TOKENS, H):
            raise RuntimeError(
                f"Unexpected layer {index} shape: "
                f"{hidden.shape}"
            )

        captured[index] = (
            hidden.detach().cpu().float().clone()
        )

        if index == CHECKPOINT_LAYERS[-1]:
            raise StopAfterLastCheckpoint()

    return hook


for layer_index in CHECKPOINT_LAYERS:
    hooks.append(
        model.model.layers[layer_index]
        .register_forward_hook(
            make_hook(layer_index)
        )
    )

try:
    with torch.inference_mode():
        try:
            model.model(
                inputs_embeds=embeddings,
                attention_mask=torch.ones(
                    (1, TOKENS), dtype=torch.long
                ),
                use_cache=False,
            )
        except StopAfterLastCheckpoint:
            pass
finally:
    for hook in hooks:
        hook.remove()

missing = set(CHECKPOINT_LAYERS) - set(captured)

if missing:
    raise RuntimeError(
        f"Missing official checkpoints: {missing}"
    )

for layer_index in CHECKPOINT_LAYERS:
    layer_count = layer_index + 1
    destination = (
        ROOT
        / "data"
        / "qwen2.5-0.5b"
        / f"layer{layer_index}"
        / "reference_official"
    )

    destination.mkdir(parents=True, exist_ok=True)

    output = captured[layer_index][0]

    if not torch.isfinite(output).all():
        raise RuntimeError(
            f"Non-finite output at layer {layer_index}"
        )

    for pos in range(TOKENS):
        array = (
            output[pos]
            .contiguous()
            .numpy()
            .astype("<f4", copy=False)
        )

        array.tofile(
            destination / f"output_{pos}.bin"
        )

    metadata = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "layers_executed": layer_count,
        "last_layer_index": layer_index,
        "tokens": TOKENS,
        "hidden_size": H,
        "dtype": "float32",
        "attention": "eager",
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
    }

    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(
        f"{layer_count:2d} layers: "
        f"shape={tuple(output.shape)} "
        f"min={output.min().item():.6f} "
        f"max={output.max().item():.6f} "
        f"PASS"
    )

print("\nOfficial checkpoints: ALL PASS")
