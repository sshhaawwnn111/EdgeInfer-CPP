import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 載入編譯好的 EdgeInfer C++ 擴充模組
REPO_ROOT = Path(__file__).resolve().parents[1]
PY_EXT_DIR = REPO_ROOT / "build" / "python"
if str(PY_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(PY_EXT_DIR))

import edgeinfer  # noqa: E402


def resolve_tokenizer_source(model_path: Path, explicit_tokenizer: str | None) -> str:
    if explicit_tokenizer:
        return explicit_tokenizer
    local_dir = model_path.parent if model_path.is_file() else model_path
    has_local = any(
        (local_dir / name).is_file()
        for name in ("tokenizer.json", "vocab.json", "tokenizer.model", "merges.txt")
    )
    return str(local_dir) if has_local else "Qwen/Qwen2.5-0.5B-Instruct"


def build_prompt_ids(tokenizer, target_prompt_len: int) -> list[int]:
    """建構指定 Token 長度的測試 Prompt，確保與 C++ Benchmark 長度一致。"""
    base_messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {
            "role": "user",
            "content": (
                "Write a comprehensive technical explanation of how GPU memory "
                "bandwidth, tensor cores, and KV caching affect LLM inference."
            ),
        },
    ]
    base_text = tokenizer.apply_chat_template(
        base_messages, tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer.encode(base_text, add_special_tokens=False)

    # 若長度不足則重複填充普通文字 token，若超過則截斷至精確長度
    filler_ids = tokenizer.encode(" performance optimization memory bandwidth", add_special_tokens=False)
    while len(ids) < target_prompt_len:
        ids.extend(filler_ids)
    return ids[:target_prompt_len]


def benchmark_pytorch_hf(
    hf_model_id: str,
    prompt_ids: list[int],
    max_new_tokens: int,
    warmup: int,
    repeats: int,
    attn_impl: str,
    precision: str = "fp16"
) -> dict:
    assert torch.cuda.is_available(), "CUDA GPU is required for PyTorch benchmark."
    device = torch.device("cuda")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    free_before, _ = torch.cuda.mem_get_info(device)

    t_load0 = time.perf_counter()
    pt_dtype = torch.float16 if precision == "fp16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        dtype=pt_dtype,
        attn_implementation=attn_impl,
        local_files_only=Path(hf_model_id).exists(),
    ).to(device).eval()
    torch.cuda.synchronize(device)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    free_after_load, _ = torch.cuda.mem_get_info(device)
    vram_used_mib = (free_before - free_after_load) / (1024 ** 2)

    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_tensor)

    gen_kwargs = dict(
        input_ids=input_tensor,
        attention_mask=attention_mask,
        do_sample=False,
        use_cache=True,
        eos_token_id=None, # 強制忽略 EOS，讓 PyTorch 也完整跑滿 64 個 Tokens
        pad_token_id=model.config.eos_token_id,
    )

    # Warm-up
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model.generate(**gen_kwargs, max_new_tokens=max_new_tokens)
            torch.cuda.synchronize(device)

    ttft_list = []
    decode_list = []
    e2e_list = []
    output_tokens = []

    with torch.inference_mode():
        for _ in range(repeats):
            # 1. 獨立量測 Prefill + 1st Token (TTFT)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model.generate(**gen_kwargs, max_new_tokens=1)
            torch.cuda.synchronize(device)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            # 2. 量測完整生成 (Prefill + N Tokens)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            out = model.generate(**gen_kwargs, max_new_tokens=max_new_tokens)
            torch.cuda.synchronize(device)
            e2e_ms = (time.perf_counter() - t1) * 1000.0

            generated = out[0, len(prompt_ids):].tolist()
            output_tokens = generated
            decode_ms = max(e2e_ms - ttft_ms, 1e-3)

            ttft_list.append(ttft_ms)
            decode_list.append(decode_ms)
            e2e_list.append(e2e_ms)

    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # 徹底釋放 PyTorch 顯存，避免影響接下來的 EdgeInfer 测试
    del model, input_tensor, attention_mask
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    med_ttft = statistics.median(ttft_list)
    med_decode = statistics.median(decode_list)
    med_e2e = statistics.median(e2e_list)
    decode_steps = max(len(output_tokens) - 1, 1)

    return {
        "name": f"PyTorch HF ({attn_impl})",
        "load_ms": load_ms,
        "ttft_ms": med_ttft,
        "decode_ms": med_decode,
        "e2e_ms": med_e2e,
        "decode_tps": decode_steps / (med_decode / 1000.0),
        "e2e_tps": len(output_tokens) / (med_e2e / 1000.0),
        "vram_mib": max(vram_used_mib, peak_alloc_mib),
        "tokens": output_tokens,
    }


def benchmark_edgeinfer(
    model_path: str,
    prompt_ids: list[int],
    max_new_tokens: int,
    warmup: int,
    repeats: int,
    max_prefill_tokens: int,
    precision: str = "fp16"
) -> dict:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    free_before, _ = torch.cuda.mem_get_info(device)

    t_load0 = time.perf_counter()
    ei_prec = edgeinfer.Precision.FP16 if precision == "fp16" else edgeinfer.Precision.FP32
    engine = edgeinfer.InferenceEngine(
        model_path,
        ei_prec,
        max_prefill_tokens=max_prefill_tokens,
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    free_after_load, _ = torch.cuda.mem_get_info(device)
    vram_used_mib = (free_before - free_after_load) / (1024 ** 2)

    # Warm-up (non-streaming)
    for _ in range(warmup):
        _ = engine.generate(prompt_ids, max_new_tokens)

    ttft_list = []
    decode_list = []
    e2e_list = []
    output_tokens = []

    for _ in range(repeats):
        t0 = time.perf_counter()
        res = engine.generate_with_timing(prompt_ids, max_new_tokens)
        e2e_ms = (time.perf_counter() - t0) * 1000.0

        ttft_list.append(res.timings.prefill_and_first_token_ms)
        decode_list.append(res.timings.decode_ms)
        e2e_list.append(e2e_ms)
        output_tokens = list(res.tokens)

    med_ttft = statistics.median(ttft_list)
    med_decode = statistics.median(decode_list)
    med_e2e = statistics.median(e2e_list)
    decode_steps = max(len(output_tokens) - 1, 1)

    return {
        "name": "EdgeInfer-CPP (FP16)",
        "load_ms": load_ms,
        "ttft_ms": med_ttft,
        "decode_ms": med_decode,
        "e2e_ms": med_e2e,
        "decode_tps": decode_steps / (med_decode / 1000.0),
        "e2e_tps": len(output_tokens) / (med_e2e / 1000.0),
        "vram_mib": vram_used_mib,
        "tokens": output_tokens,
    }


def run_suite(args, tokenizer):
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("Running full 3-table benchmark suite (Non-Streaming)...\n")

    # 預先準備三種長度的測試 Prompt
    prompts = {
        32: build_prompt_ids(tokenizer, 32),
        64: build_prompt_ids(tokenizer, 64),
        120: build_prompt_ids(tokenizer, 120),
    }

    # --- Table 1: Headline Comparison (Prompt Length Scaling, FP16, max_prefill=128) ---
    t1_configs = [(32, 64), (64, 64), (120, 8)]
    t1_rows = []
    for plen, glen in t1_configs:
        print(f"[Table 1] Benchmarking Prompt={plen}, Gen={glen}, FP16, max_prefill=128...")
        pt = benchmark_pytorch_hf(args.hf_model, prompts[plen], glen, args.warmup, args.repeats, args.hf_attn, "fp16")
        ei = benchmark_edgeinfer(args.edgeinfer_model, prompts[plen], glen, args.warmup, args.repeats, 128, "fp16")
        parity = f"{glen}/{glen} EXACT" if pt["tokens"] == ei["tokens"] else "MISMATCH"
        t1_rows.append((plen, glen, pt, ei, parity))

    # --- Table 2: Chunked Prefill Ablation (Prompt=64, Gen=64, FP16) ---
    print("\n[Table 2] Benchmarking Chunked Prefill (max_prefill_tokens = 16, 32, 64, 128)...")
    pt_t2 = t1_rows[1][2]  # 直接複用 Table 1 的 Prompt=64, Gen=64 PyTorch 結果，省去重複跑
    t2_rows = []
    for chunk in (16, 32, 64, 128):
        ei = benchmark_edgeinfer(args.edgeinfer_model, prompts[64], 64, args.warmup, args.repeats, chunk, "fp16")
        chunks_cnt = (64 + chunk - 1) // chunk
        t2_rows.append((chunk, chunks_cnt, pt_t2, ei))

    # --- Table 3: Precision Scaling (Prompt=32, Gen=64, max_prefill=64, FP32 vs FP16) ---
    print("\n[Table 3] Benchmarking FP32 vs FP16 (Prompt=32, Gen=64, max_prefill=64)...")
    pt_fp32 = benchmark_pytorch_hf(args.hf_model, prompts[32], 64, args.warmup, args.repeats, args.hf_attn, "fp32")
    ei_fp32 = benchmark_edgeinfer(args.edgeinfer_model, prompts[32], 64, args.warmup, args.repeats, 64, "fp32")
    pt_fp16 = t1_rows[0][2]  # 直接複用 Table 1 的 Prompt=32, Gen=64 PyTorch FP16 結果
    ei_fp16 = t1_rows[0][3]  # 直接複用 Table 1 的 Prompt=32, Gen=64 EdgeInfer FP16 結果

    # ================= 輸出可直接貼入 README.md 的 Markdown 表格 =================
    print("\n" + "=" * 80)
    print("### Table 1: Headline Performance — PyTorch HF (SDPA) vs. EdgeInfer-CPP (FP16)\n")
    print("| Prompt / Gen | Engine | TTFT (ms) | Decode (ms) | End-to-End (ms) | Decode TPS | VRAM (MiB) | Parity |")
    print("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for plen, glen, pt, ei, parity in t1_rows:
        print(f"| {plen} / {glen} | PyTorch HF | {pt['ttft_ms']:.2f} | {pt['decode_ms']:.2f} | {pt['e2e_ms']:.2f} | {pt['decode_tps']:.2f} | {pt['vram_mib']:.0f} | Baseline |")
        print(
            f"| **{plen} / {glen}** | **EdgeInfer-CPP** | "
            f"**{ei['ttft_ms']:.2f} ({pt['ttft_ms']/ei['ttft_ms']:.2f}x)** | "
            f"**{ei['decode_ms']:.2f} ({pt['decode_ms']/ei['decode_ms']:.2f}x)** | "
            f"**{ei['e2e_ms']:.2f} ({pt['e2e_ms']/ei['e2e_ms']:.2f}x)** | "
            f"**{ei['decode_tps']:.2f}** | {ei['vram_mib']:.0f} | **{parity}** |"
        )

    print("\n### Table 2: Chunked Prefill Ablation (`prompt_len=64, max_new_tokens=64, FP16`)\n")
    print("| `max_prefill_tokens` | Prefill Chunks | TTFT (ms) | vs. PyTorch SDPA | Decode TPS | VRAM (MiB) |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for chunk, chunks_cnt, pt, ei in t2_rows:
        print(
            f"| `{chunk}` | {chunks_cnt} | {ei['ttft_ms']:.2f} | "
            f"{pt['ttft_ms']/ei['ttft_ms']:.2f}x | {ei['decode_tps']:.2f} | {ei['vram_mib']:.0f} |"
        )

    print("\n### Table 3: Precision Scaling (`prompt_len=32, max_new_tokens=64, max_prefill=64`)\n")
    print("| Engine | Precision | TTFT (ms) | Decode TPS | End-to-End (ms) | VRAM (MiB) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, prec, r in [
        ("PyTorch HF (SDPA)", "FP32", pt_fp32),
        ("**EdgeInfer-CPP**", "**FP32**", ei_fp32),
        ("PyTorch HF (SDPA)", "FP16", pt_fp16),
        ("**EdgeInfer-CPP**", "**FP16**", ei_fp16),
    ]:
        print(f"| {name} | {prec} | {r['ttft_ms']:.2f} | {r['decode_tps']:.2f} | {r['e2e_ms']:.2f} | {r['vram_mib']:.0f} |")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch HF vs EdgeInfer-CPP (Non-Streaming FP16)"
    )
    parser.add_argument("--edgeinfer-model", default="models/qwen2.5-0.5b")
    parser.add_argument("--hf-model", default="models/qwen2.5-0.5b")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-prefill-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--hf-attn",
        choices=("sdpa", "eager"),
        default="sdpa",
        help="PyTorch attention implementation (sdpa = default optimized, eager = unfused)",
    )
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Run the full 3-table ablation benchmark suite and print Markdown tables.",
    )
    args = parser.parse_args()

    tok_src = resolve_tokenizer_source(Path(args.edgeinfer_model), args.tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=True)

    if args.suite:
        run_suite(args, tokenizer)
        return
    
    prompt_ids = build_prompt_ids(tokenizer, args.prompt_len)

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")
    print(
        f"Config: prompt_len={len(prompt_ids)} | max_new_tokens={args.max_new_tokens} | "
        f"warmup={args.warmup} | repeats={args.repeats} | mode=Non-Streaming FP16\n"
    )

    print("[1/2] Running PyTorch Hugging Face benchmark...")
    pt_res = benchmark_pytorch_hf(
        hf_model_id=args.hf_model,
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        warmup=args.warmup,
        repeats=args.repeats,
        attn_impl=args.hf_attn,
    )

    print("[2/2] Running EdgeInfer-CPP non-streaming benchmark...")
    ei_res = benchmark_edgeinfer(
        model_path=args.edgeinfer_model,
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        warmup=args.warmup,
        repeats=args.repeats,
        max_prefill_tokens=args.max_prefill_tokens,
    )

    # 計算加速倍率與資源節省
    ttft_speedup = pt_res["ttft_ms"] / ei_res["ttft_ms"]
    decode_speedup = ei_res["decode_tps"] / pt_res["decode_tps"]
    e2e_speedup = pt_res["e2e_ms"] / ei_res["e2e_ms"]
    vram_ratio = pt_res["vram_mib"] / max(ei_res["vram_mib"], 1.0)

    # 比對生成序列一致性（到第一個 EOS 之前）
    def trim_eos(toks):
        return toks[: toks.index(tokenizer.eos_token_id)] if tokenizer.eos_token_id in toks else toks

    pt_trimmed = trim_eos(pt_res["tokens"])
    ei_trimmed = trim_eos(ei_res["tokens"])
    exact_match = pt_res["tokens"] == ei_res["tokens"]

    print("\n" + "=" * 78)
    print(f"{'Metric':<28} | {'PyTorch HF':>14} | {'EdgeInfer-CPP':>14} | {'Speedup / Diff':>14}")
    print("-" * 78)
    print(f"{'Model Load (ms)':<28} | {pt_res['load_ms']:>14.2f} | {ei_res['load_ms']:>14.2f} | {'-':>14}")
    print(f"{'Prefill + 1st Tok (ms)':<28} | {pt_res['ttft_ms']:>14.2f} | {ei_res['ttft_ms']:>14.2f} | {ttft_speedup:>13.2f}x")
    print(f"{'Decode Latency (ms)':<28} | {pt_res['decode_ms']:>14.2f} | {ei_res['decode_ms']:>14.2f} | {pt_res['decode_ms']/ei_res['decode_ms']:>13.2f}x")
    print(f"{'End-to-End Latency (ms)':<28} | {pt_res['e2e_ms']:>14.2f} | {ei_res['e2e_ms']:>14.2f} | {e2e_speedup:>13.2f}x")
    print(f"{'Decode-only TPS':<28} | {pt_res['decode_tps']:>14.2f} | {ei_res['decode_tps']:>14.2f} | {decode_speedup:>13.2f}x")
    print(f"{'End-to-End TPS':<28} | {pt_res['e2e_tps']:>14.2f} | {ei_res['e2e_tps']:>14.2f} | {ei_res['e2e_tps']/pt_res['e2e_tps']:>13.2f}x")
    print(f"{'VRAM Footprint (MiB)':<28} | {pt_res['vram_mib']:>14.1f} | {ei_res['vram_mib']:>14.1f} | {vram_ratio:>12.2f}x less")
    print("=" * 78)
    print(f"Greedy Token Parity (all {len(ei_res['tokens'])} tokens): {'EXACT MATCH' if exact_match else 'MISMATCH'}")
    if not exact_match:
        print(f"  PyTorch first 15 IDs  : {pt_trimmed[:15]}")
        print(f"  EdgeInfer first 15 IDs: {ei_trimmed[:15]}")


if __name__ == "__main__":
    main()