
from pathlib import Path
import json
import numpy as np
import torch
import transformers

from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/qwen2.5-0.5b/layer0"
MODEL = ROOT / "models/qwen2.5-0.5b"
OUT = DATA / "reference_official"
OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(1)

H = 896
T = 5

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)

# Read the exact same embeddings used by EdgeInfer.
inputs = []
for pos in range(T):
    x = np.fromfile(
        DATA / f"input_{pos}.bin",
        dtype="<f4"
    )
    assert x.size == H
    inputs.append(x.copy())

# Shape [batch=1, tokens=5, hidden=896]
embeddings = torch.from_numpy(
    np.stack(inputs, axis=0)
).unsqueeze(0).float()

# Load the original Hugging Face model.
# Keep everything on CPU in FP32 to establish
# a reference independent of CUDA kernels.
model = AutoModelForCausalLM.from_pretrained(
    str(MODEL),
    torch_dtype=torch.float32,
    attn_implementation="eager",
    local_files_only=True,
).eval().cpu()

class Layer0Captured(Exception):
    def __init__(self, hidden):
        self.hidden = hidden

def capture_layer0(module, args, output):
    # Transformers versions may return tensor or tuple.
    hidden = output[0] if isinstance(output, tuple) else output

    # Capture the original Layer 0 result and stop
    # before unnecessary remaining decoder layers.
    raise Layer0Captured(
        hidden.detach().cpu().float().clone()
    )

handle = model.model.layers[0].register_forward_hook(
    capture_layer0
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
except Layer0Captured as exc:
    layer_output = exc.hidden
finally:
    handle.remove()

assert layer_output.shape == (1, T, H)
assert torch.isfinite(layer_output).all()

# Expected output from the original Hugging Face
# Decoder Layer, before the model's final RMSNorm.
official = layer_output[0].numpy()

# Compare against our independent PyTorch reference.
all_pass = True

for pos in range(T):
    expected = official[pos]

    reference = np.fromfile(
        DATA / "reference" / f"output_{pos}.bin",
        dtype="<f4"
    )

    assert reference.size == H

    diff = np.abs(
        expected.astype(np.float64)
        - reference.astype(np.float64)
    )

    tolerance = 1e-3 + 1e-3 * np.abs(expected)
    failures = int(np.count_nonzero(diff > tolerance))

    max_abs = float(diff.max())
    rmse = float(np.sqrt(np.mean(diff * diff)))

    passed = failures == 0
    all_pass &= passed

    print(
        f"Position {pos}: "
        f"max_abs={max_abs:.6e} "
        f"rmse={rmse:.6e} "
        f"failures={failures} "
        f"{'PASS' if passed else 'FAIL'}"
    )

    expected.astype("<f4").tofile(
        OUT / f"output_{pos}.bin"
    )

metadata = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "layer": 0,
    "dtype": "float32",
    "transformers_version": transformers.__version__,
    "pytorch_version": torch.__version__,
    "attention_implementation": "eager",
    "tokens": T,
    "hidden_size": H,
}

(OUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print(
    "\nHF vs custom PyTorch:",
    "ALL PASS" if all_pass else "FAIL"
)

if not all_pass:
    raise SystemExit(1)
