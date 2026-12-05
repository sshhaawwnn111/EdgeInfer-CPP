
#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--prompt-tokens", type=int, default=32)
parser.add_argument("--max-new-tokens", type=int, default=8)
parser.add_argument(
    "--model-dir", default="models/qwen2.5-0.5b"
)
parser.add_argument(
    "--out", default="data/qwen2.5-0.5b/long_context"
)
args = parser.parse_args()

CONTEXT = 128

if (args.prompt_tokens < 1 or
    args.max_new_tokens < 1 or
    args.prompt_tokens + args.max_new_tokens > CONTEXT):
    parser.error("Invalid requested sequence length")

torch.set_num_threads(1)

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct",
    trust_remote_code=False,
)

# Use normal natural-language text, then truncate
# to an exact number of prompt tokens.
text = (
    "The following is a discussion about GPU inference, "
    "CUDA kernels, memory bandwidth, transformer models, "
    "and numerical correctness. "
) * 30

all_ids = tokenizer.encode(
    text, add_special_tokens=False
)

if len(all_ids) < args.prompt_tokens:
    raise RuntimeError("Insufficient prompt tokens")

prompt_ids = all_ids[:args.prompt_tokens]
sequence = prompt_ids.copy()
generated = []

model = AutoModelForCausalLM.from_pretrained(
    args.model_dir,
    torch_dtype=torch.float32,
    attn_implementation="eager",
    local_files_only=True,
).eval().cpu()

with torch.inference_mode():
    for step in range(args.max_new_tokens):
        input_ids = torch.tensor(
            [sequence], dtype=torch.long
        )

        # Recompute the full prefix each time:
        # independent of EdgeInfer's KV cache.
        logits = model(
            input_ids=input_ids,
            use_cache=False
        ).logits[0, -1]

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

(out / "prompt_ids.txt").write_text(
    "\n".join(map(str, prompt_ids)) + "\n"
)
(out / "expected_ids.txt").write_text(
    "\n".join(map(str, generated)) + "\n",
    encoding="utf-8"
)

prompt_text = tokenizer.decode(
    prompt_ids,
    skip_special_tokens=False
)
generated_text = tokenizer.decode(
    generated,
    skip_special_tokens=False
)

(out / "generated_text.txt").write_text(
    generated_text,
    encoding="utf-8"
)

(out / "metadata.json").write_text(
    json.dumps({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "prompt": prompt_text,
        "prompt_length": len(prompt_ids),
        "new_tokens": args.max_new_tokens,
        "prompt_ids": prompt_ids,
        "expected_ids": generated,
        "generated_text": generated_text,
        "dtype": "float32",
        "decoding": "greedy",
        "reference": "Hugging Face full-prefix FP32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\nPrompt IDs:", prompt_ids)
print("Generated IDs:", generated)
print("Generated text:", repr(generated_text))
print("\nHF long-context reference: PASS")
