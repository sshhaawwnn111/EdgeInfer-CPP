import argparse
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "build" / "python"))

import edgeinfer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/qwen2.5-0.5b")
    parser.add_argument(
        "--tokenizer",
        help="Tokenizer directory or Hugging Face model ID",
    )
    parser.add_argument("--prompt", default="用一句話介紹你自己")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    args = parser.parse_args()

    model_path = Path(args.model)
    local_tokenizer_dir = model_path.parent if model_path.is_file() else model_path
    has_local_tokenizer = any(
        (local_tokenizer_dir / name).is_file()
        for name in (
            "tokenizer.json",
            "vocab.json",
            "tokenizer.model",
            "merges.txt",
            "spiece.model",
        )
    )
    tokenizer_source = args.tokenizer
    if tokenizer_source is None:
        tokenizer_source = (
            str(local_tokenizer_dir)
            if has_local_tokenizer
            else "Qwen/Qwen2.5-0.5B-Instruct"
        )

    print(
        f"Loading tokenizer from {tokenizer_source} and EdgeInfer "
        f"{args.precision.upper()} engine from {args.model}..."
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            use_fast=True,
        )
    except ImportError as exc:
        if "protobuf" in str(exc).lower():
            raise SystemExit(
                "Tokenizer loading requires protobuf. Install it in this "
                "Python environment with: python3 -m pip install protobuf"
            ) from exc
        raise

    precision = (
        edgeinfer.Precision.FP16
        if args.precision == "fp16"
        else edgeinfer.Precision.FP32
    )
    engine = edgeinfer.InferenceEngine(
        args.model, precision, max_prefill_tokens=16
    )

    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": args.prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    print("\n=== Prompt ===")
    print(args.prompt)
    print("\n=== EdgeInfer-CPP Response ===")

    generated_ids = []
    window_ids = []
    printed_window_text = ""

    t0 = time.perf_counter()
    t_first_token = None

    def on_token(token_id: int) -> bool:
        nonlocal t_first_token, printed_window_text
        if t_first_token is None:
            t_first_token = time.perf_counter()
        if token_id == tokenizer.eos_token_id:
            return False

        generated_ids.append(token_id)
        window_ids.append(token_id)

        # O(1) 滑動視窗解碼：整包視窗不含不完整 UTF-8 字元時，一次印出並清空視窗
        window_text = tokenizer.decode(window_ids, skip_special_tokens=True)
        if window_text and "\ufffd" not in window_text:
            print(window_text, end="", flush=True)
            window_ids.clear()
        return True

    engine.generate_stream(
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        on_token=on_token,
    )
    t_end = time.perf_counter()
    print()

    # 指標計算：嚴格區分 TTFT (Prefill + 1st token) 與後續 (N - 1) 個 Token 的 Streaming Decode Speed
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = ((t_first_token - t0) * 1000.0) if t_first_token is not None else total_ms

    decode_tokens = len(generated_ids) - 1
    if decode_tokens > 0 and t_first_token is not None:
        decode_sec = max(t_end - t_first_token, 1e-6)
        decode_tps_str = f"{decode_tokens / decode_sec:.1f} TPS"
    else:
        decode_tps_str = "N/A (single token)"

    print(
        f"\n[Metrics] Prompt: {len(prompt_ids)} tokens | "
        f"Generated: {len(generated_ids)} tokens | "
        f"TTFT: {ttft_ms:.2f} ms | "
        f"Stream Decode: {decode_tps_str} | "
        f"End-to-End: {total_ms:.2f} ms"
    )

if __name__ == "__main__":
    main()