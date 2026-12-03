
#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

parser = argparse.ArgumentParser()
parser.add_argument("--prompt", default="Hello")
parser.add_argument("--max-new-tokens", type=int, default=5)
parser.add_argument(
    "--model-dir",
    default="models/qwen2.5-0.5b"
)
parser.add_argument(
    "--out",
    default="data/qwen2.5-0.5b/greedy_reference"
)
args = parser.parse_args()

torch.set_num_threads(1)

# Day 21A: existing single-token GQA has
# a maximum context length of 16.
MAX_CONTEXT = 16

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct",
    trust_remote_code=False,
)

prompt_ids = tokenizer.encode(
    args.prompt,
    add_special_tokens=False
)

if len(prompt_ids) == 0:
    raise ValueError("Prompt must contain tokens")

if args.max_new_tokens < 1:
    raise ValueError("max-new-tokens must be positive")

# To predict N tokens, the model consumes
# prompt_length + N - 1 tokens.
# Keep the total sequence within 16 as well.
if len(prompt_ids) + args.max_new_tokens > MAX_CONTEXT:
    raise ValueError(
        "Prompt plus generated tokens exceeds "
        "the Day 21A 16-token limit"
    )

model = AutoModelForCausalLM.from_pretrained(
    args.model_dir,
    torch_dtype=torch.float32,
    attn_implementation="eager",
    local_files_only=True,
).eval().cpu()

sequence = list(prompt_ids)
generated = []

with torch.inference_mode():
    for step in range(args.max_new_tokens):
        input_ids = torch.tensor(
            [sequence],
            dtype=torch.long
        )

        # Independent full-prefix reference.
        result = model(
            input_ids=input_ids,
            use_cache=False
        )

        logits = result.logits[0, -1]

        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite HF logits")

        next_id = int(torch.argmax(logits).item())

        generated.append(next_id)
        sequence.append(next_id)

        print(
            f"Step {step}: token_id={next_id} "
            f"token={tokenizer.convert_ids_to_tokens(next_id)!r}"
        )

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

def write_ids(path, ids):
    path.write_text(
        "\n".join(str(x) for x in ids) + "\n",
        encoding="utf-8"
    )

write_ids(out / "prompt_ids.txt", prompt_ids)
write_ids(out / "expected_ids.txt", generated)

decoded = tokenizer.decode(
    generated,
    skip_special_tokens=False
)

(out / "generated_text.txt").write_text(
    decoded,
    encoding="utf-8"
)

(out / "metadata.json").write_text(
    json.dumps(
        {
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "prompt": args.prompt,
            "prompt_ids": prompt_ids,
            "generated_ids": generated,
            "generated_text": decoded,
            "dtype": "float32",
            "decoding": "greedy",
            "reference": "HF full-prefix forward",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nPrompt IDs:", prompt_ids)
print("Generated IDs:", generated)
print("Generated text:", repr(decoded))
print("\nHF greedy reference: ALL PASS")
