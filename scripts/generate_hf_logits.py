
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model", default="models/qwen2.5-0.5b"
)
parser.add_argument(
    "--input-dir", default="data/qwen2.5-0.5b/layer0"
)
parser.add_argument(
    "--out", default="data/qwen2.5-0.5b/model_head_data/reference_official"
)
args = parser.parse_args()

torch.set_num_threads(1)

H = 896
T = 5
V = 151936

inputs = []
for pos in range(T):
    path = Path(args.input_dir) / f"input_{pos}.bin"
    arr = np.fromfile(path, dtype="<f4")

    if arr.size != H or not np.isfinite(arr).all():
        raise ValueError(f"Invalid {path}")

    inputs.append(arr.copy())

embeddings = torch.from_numpy(
    np.stack(inputs)
).unsqueeze(0).float()

model = AutoModelForCausalLM.from_pretrained(
    args.model,
    torch_dtype=torch.float32,
    attn_implementation="eager",
    local_files_only=True,
).eval().cpu()

with torch.inference_mode():
    result = model(
        inputs_embeds=embeddings,
        attention_mask=torch.ones(
            (1, T), dtype=torch.long
        ),
        use_cache=False,
    )

logits = result.logits

if tuple(logits.shape) != (1, T, V):
    raise ValueError(
        f"Unexpected logits shape: {logits.shape}"
    )

if not torch.isfinite(logits).all():
    raise ValueError("Non-finite logits")

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

for pos in range(T):
    values = (
        logits[0, pos].contiguous().numpy()
        .astype("<f4", copy=False)
    )

    values.tofile(out / f"logits_{pos}.bin")

    token_id = int(np.argmax(values))

    print(
        f"Position {pos}: "
        f"argmax={token_id} "
        f"max_logit={float(values.max()):.6f} PASS"
    )

metadata = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "dtype": "float32",
    "tokens": T,
    "vocab_size": V,
    "pytorch": torch.__version__,
    "transformers": transformers.__version__,
}

(out / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nHF logits reference: ALL PASS")
