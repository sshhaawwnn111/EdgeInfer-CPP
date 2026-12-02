
from pathlib import Path
import json
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/qwen2.5-0.5b/layer0"
MODEL_DIR = ROOT / "models/qwen2.5-0.5b"
OUT = ROOT / "data/qwen2.5-0.5b/layer1/reference_official"
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(1)

H = 896
T = 5

inputs = []

for pos in range(T):
    x = np.fromfile(
        DATA / f"input_{pos}.bin",
        dtype="<f4"
    )

    if x.size != H:
        raise ValueError(f"Invalid input_{pos}")

    inputs.append(x.copy())

embeddings = torch.from_numpy(
    np.stack(inputs)
).unsqueeze(0).float()

model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_DIR),
    dtype=torch.float32,
    attn_implementation="eager",
    local_files_only=True,
).eval().cpu()

class CapturedLayer(Exception):
    def __init__(self, output):
        self.output = output

def capture_layer1(module, args, output):
    hidden = output[0] if isinstance(output, tuple) else output

    raise CapturedLayer(
        hidden.detach().cpu().float().clone()
    )

hook = model.model.layers[1].register_forward_hook(
    capture_layer1
)

try:
    with torch.inference_mode():
        model.model(
            inputs_embeds=embeddings,
            attention_mask=torch.ones(
                (1, T), dtype=torch.long
            ),
            use_cache=False,
        )
except CapturedLayer as result:
    output = result.output
else:
    raise RuntimeError("Layer 1 hook was not triggered")
finally:
    hook.remove()

if tuple(output.shape) != (1, T, H):
    raise ValueError(f"Unexpected shape: {output.shape}")

if not torch.isfinite(output).all():
    raise ValueError("Non-finite official output")

for pos in range(T):
    array = (
        output[0, pos]
        .contiguous()
        .numpy()
        .astype("<f4", copy=False)
    )

    array.tofile(OUT / f"output_{pos}.bin")

    print(
        f"Position {pos}: "
        f"shape={array.shape} "
        f"min={array.min():.6f} "
        f"max={array.max():.6f} PASS"
    )

metadata = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "captured_layer_index": 1,
    "dtype": "float32",
    "tokens": T,
    "transformers": transformers.__version__,
    "torch": torch.__version__,
}

(OUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nOfficial Layer 1 reference: ALL PASS")
