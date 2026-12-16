# EdgeInfer-CPP
**A correctness-first C++17/CUDA inference runtime for Qwen2.5-0.5B-Instruct.**

EdgeInfer-CPP implements a small, inspectable LLM inference stack with C++17, CUDA,
cuBLAS, and pybind11. It loads Hugging Face `model.safetensors` files directly,
composes decoder layers and KV caches, and supports FP32 and FP16 execution.

This is an experimental systems project for learning and benchmarking inference
internals. It is not a production LLM serving engine.
![EdgeInfer-CPP Streaming Demo](assets/chat_demo.gif)

## Status

- Full 24-layer Qwen2.5-0.5B forward execution is implemented.
- Native `.safetensors` loading supports BF16, FP16, and FP32 source tensors.
- FP32 and FP16 model weights are supported.
- Greedy token generation is available through the C++ and Python APIs.
- Prompt prefill is processed in configurable chunks.
- Decode is single-sequence and token-at-a-time.
- The maximum context length is 128 tokens.
- FP32 forward output has been cross-checked against Hugging Face Transformers.
- FP16 and FP32 measured results show greedy token parity in the benchmark cases below.

## Highlights

- Native C++ parsing of Hugging Face Safetensors files
- Qwen-style split-half RoPE
- Grouped-query attention with 14 query heads and 2 KV heads
- Preallocated contiguous KV cache
- RMSNorm, SwiGLU, residual, and projection operators
- cuBLAS-backed linear projections
- Chunked causal prefill and autoregressive decode
- Tied embedding and LM-head storage
- CUDA Graph decode capture
- Optional pybind11 bindings and Hugging Face tokenizer integration

## Architecture

```text
Token IDs
    |
    v
Tied Embedding / LM Head Weight
    |
    v
+---------------------------+
| 24 x Qwen2.5 Decoder      |
|                           |
|  RMSNorm                  |
|  Q/K/V projections        |
|  Q/K RoPE                 |
|  Append K/V to KV cache   |
|  Causal grouped attention |
|  Output projection        |
|  Residual                 |
|  RMSNorm                  |
|  Gate and Up projections  |
|  SiLU(Gate) * Up          |
|  Down projection          |
|  Residual                 |
+---------------------------+
    |
    v
Final RMSNorm
    |
    v
LM Head
    |
    v
Next Token
```

### Model Configuration

| Setting | Qwen2.5-0.5B-Instruct |
|---|---:|
| Hidden size | 896 |
| Decoder layers | 24 |
| Query heads | 14 |
| KV heads | 2 |
| Head dimension | 64 |
| MLP intermediate size | 4,864 |
| Vocabulary size | 151,936 |
| RMSNorm epsilon | `1e-6` |
| RoPE theta | `1,000,000` |
| Execution precision | FP32 or FP16 |
| Maximum context | 128 tokens |
| Default prefill chunk | 16 tokens |


## Test Suite

The CTest suite covers CUDA operators, attention, KV cache behavior, decoder
composition, native Safetensors loading, and model generation.

```text
OperatorIntegration         Passed
KVCacheRuntime              Passed
LinearCorrectness           Passed
AttentionLayerCorrectness   Passed
CausalGQACorrectness        Passed
TransformerOpsCorrectness   Passed
DecoderLayerCorrectness     Passed
SafetensorsLoader           Passed
QwenGreedyGeneration        Passed

100% tests passed, 0 tests failed out of 9
Total Test time (real) = 11.12 sec
```

The wall time is the complete test suite time, not model inference latency.
`QwenGreedyGeneration` requires a local model and generated Hugging Face
reference data; the operator and Safetensors fixture tests do not.

## Performance Benchmark (PyTorch HF vs. EdgeInfer-CPP)
### 1. Optimization Progression (Ablation Study)

The optimization stages below use a standardized workload:
`prompt_len = 32`, `gen_len = 8`, `max_prefill_tokens = 16`, median over 5 runs.
Every stage was guided by Nsight Systems and Nsight Compute profiling and
preserves bit-exact greedy token parity.

| Stage | Optimization Milestone | TTFT / Prefill (ms) | Decode (7 tok, ms) | TPOT (ms/tok) | Decode TPS | End-to-End (ms) | VRAM (MiB) | Key Bottleneck Resolved |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | Naive FP32, sequential prefill | 395.295	 | 89.174	 | 12.74 | 78.479 | 484.5 | 2054 | Serialized GEMV prefill and runtime `cudaMalloc` churn |
| **Stage 1** | Skip redundant prefill LM head and zero allocation | 291.56 (**1.36x**) | 88.85 | 12.69 | 78.79 | 380.06 (**1.27x**) | 2054 | Removed 31 unused vocabulary projections and 685 `cudaMalloc` calls |
| **Stage 2** | Chunked batched prefill (`GEMV` to `GEMM`) | 29.12 (**13.57x**) | 89.06 | 12.72 | 78.60 | 118.34 (**4.09x**) | 2086 | Replaced prompt processing with tiled cuBLAS `SGEMM`, reducing launches by 76.3% |
| **Stage 3** | FP16 mixed precision (`cublasGemmEx`) | 14.28 (**27.68x**) | 55.60 | 7.94 | 125.90 | 69.95 (**6.93x**) | 1102 | Halved weight DRAM traffic and enabled Tensor Cores |
| **Stage 4** | Fused QKV and Gate-Up weights | 13.74 (**28.77x**) | 52.34 | 7.48 | 133.73 | 66.10 (**7.33x**) | 1054 | Improved small Q/K/V GEMM utilization and weight streaming efficiency |
| **Stage 5** | **CUDA Graph decode capture** | **13.17 (30.02x)** | **50.80** | **7.26** | **137.79** | **65.00 (7.45x)** | **1054** | Reduced host `cudaLaunchKernel` calls by 80.5%, from 2,504 to 488 |

The TTFT and end-to-end speedups are relative to the FP32 baseline.
Decode TPS and TPOT describe the 7 generated decode tokens after first-token
prefill.


Evaluated on **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, Ada Lovelace)** with **Qwen2.5-0.5B-Instruct** in non-streaming mode (median over 5 timed runs after warmup, greedy decoding). Reproduce all tables below with:

```bash
python3 benchmarks/compare_pytorch.py --suite --repeats 5
```

### 2. Headline Comparison (`FP16`, `max_prefill_tokens=128`)

| Prompt / Gen Tokens | Engine | TTFT (ms) | Decode (ms) | End-to-End (ms) | Decode TPS | VRAM (MiB) | Greedy Parity |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 32 / 64 | PyTorch HF (SDPA) | 11.47 | 713.71 | 724.93 | 88.27 | 992 | Baseline |
| **32 / 64** | **EdgeInfer-CPP** | **7.51 (1.53x)** | **469.10 (1.52x)** | **476.64 (1.52x)** | **134.30** | 1212 | **64/64 EXACT** |
| 64 / 64 | PyTorch HF (SDPA) | 11.21 | 648.05 | 659.34 | 97.21 | 992 | Baseline |
| **64 / 64** | **EdgeInfer-CPP** | **9.62 (1.17x)** | **507.69 (1.28x)** | **517.44 (1.27x)** | **124.09** | 1212 | **64/64 EXACT** |
| 120 / 8 | PyTorch HF (SDPA) | 12.67 | 79.48 | 92.55 | 88.07 | 992 | Baseline |
| **120 / 8** | **EdgeInfer-CPP** | **15.26 (0.83x)** | **60.22 (1.32x)** | **75.50 (1.23x)** | **116.25** | 1212 | **8/8 EXACT** |

### 3. Chunked Prefill Ablation (`prompt_len=64, max_new_tokens=64, FP16`)

| `max_prefill_tokens` | Prefill Chunks | TTFT (ms) | vs. PyTorch SDPA | Decode TPS | VRAM (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `16` | 4 | 23.72 | 0.47x | 124.13 | 1050 |
| `32` | 2 | 14.13 | 0.79x | 124.02 | 1068 |
| `64` | 1 | 9.69 | 1.16x | 123.98 | 1102 |
| `128` | 1 | 9.63 | 1.16x | 124.07 | 1212 |

### 4. Precision Scaling (`prompt_len=32, max_new_tokens=64, max_prefill=64`)

| Engine | Precision | TTFT (ms) | Decode TPS | End-to-End (ms) | VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch HF (SDPA) | FP32 | 15.61 | 75.41 | 851.30 | 2000 |
| **EdgeInfer-CPP** | **FP32** | **13.76** | **79.47** | **806.62** | 2156 |
| PyTorch HF (SDPA) | FP16 | 11.47 | 88.27 | 724.93 | 992 |
| **EdgeInfer-CPP** | **FP16** | **7.51** | **134.30** | **476.64** | 1212 |

### Key Takeaways
- **1.52x End-to-End Speedup with Exact Parity:** Eliminating Python framework dispatch via CUDA Graph decode capture and fused QKV/Gate-Up projections yields **134.30 Decode TPS** (vs. 88.27 TPS in PyTorch HF) with bit-exact token parity.
- **Configurable Memory-Latency Trade-off:** Tuning `max_prefill_tokens` allows trading +52 MiB of workspace VRAM (`1050 -> 1102 MiB`) to cut 64-token prefill TTFT by **2.45x** (`23.72 -> 9.69 ms`).
- **Memory-Bandwidth Bottleneck Relief:** Moving from FP32 to FP16 mixed precision reduces VRAM footprint by **43.8%** (`2156 -> 1212 MiB`) and boosts decode throughput by **1.69x** (`79.47 -> 134.30 TPS`).

## Build

### Requirements

- Linux
- NVIDIA GPU with a usable CUDA driver
- CUDA Toolkit with cuBLAS
- CMake 3.24 or newer
- A C++17/CUDA compiler

The root CMake configuration currently targets `sm_89`, matching an RTX 4050
Ada GPU. Change `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt` for another GPU.

### Configure and Compile

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

To build without the optional Python module:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DEDGEINFER_BUILD_PYTHON=OFF
cmake --build build -j
```

## Model Setup

Download the model locally. A model directory must contain `config.json` and a
single `model.safetensors` file:

```text
models/qwen2.5-0.5b/
├── config.json
├── tokenizer files...
└── model.safetensors
```

The Safetensors loader does not require the legacy `.bin` conversion workflow.
Sharded Safetensors files are not currently supported.

## C++ Generation

```bash
./build/apps/edgeinfer_generate \
  --model-root models/qwen2.5-0.5b \
  --precision fp16 \
  --prompt-ids 40 50 60 \
  --max-new-tokens 16
```

The C++ executable prints generated token IDs. It requires callers to tokenize
text beforehand.

Run a native correctness test:

```bash
./build/operator_integration_test
./build/linear_test
./build/attention_layer_test
./build/decoder_layer_test
```

## Python Chat Example

The optional pybind11 module adds Hugging Face tokenizer support while keeping
model loading and CUDA inference in C++.

Install Python build dependencies:

```bash
python3 -m pip install pybind11 transformers protobuf
```

Configure and build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run the chat example:

```bash
PYTHONPATH=build/python python3 examples/chat_demo.py \
  --model models/qwen2.5-0.5b \
  --prompt "Introduce yourself in one sentence" \
  --precision fp16 \
  --max-new-tokens 32
```

Python calls `InferenceEngine.generate()`, `generate_with_timing()`, or
`generate_stream()`. During `generate_stream()`, a callback returning `False`
stops generation early.

## Correctness Suite with Hugging Face Data

Install reference-generation dependencies:

```bash
python3 -m pip install torch transformers
```

Place the model files under `models/qwen2.5-0.5b/`, then generate greedy
reference data and run CTest:

```bash
python scripts/generate_greedy_reference.py
ctest --test-dir build --output-on-failure
```

Reference generation uses a native Hugging Face FP32 full-prefix forward pass.
Core operator and Safetensors tests do not need model downloads.

## Repository Layout

```text
EdgeInfer-CPP/
├── CMakeLists.txt
├── include/edgeinfer/
│   ├── core/       CUDA memory and error utilities
│   ├── io/        Tensor and Safetensors loading
│   ├── kernels/   Public CUDA operator interfaces
│   ├── model/     Attention and decoder layers
│   └── runtime/   KV cache and inference engine
├── src/
│   ├── io/
│   ├── kernels/
│   ├── model/
│   └── runtime/
├── apps/           Native generation executable
├── python/         pybind11 bindings
├── examples/       Hugging Face tokenizer chat example
├── tests/          Correctness and integration tests
├── scripts/        Reference and model-generation utilities
├── benchmarks/     Benchmark sources and profiling assets
├── experiments/    Standalone CUDA kernel experiments
└── DEVLOG.md       Development milestones and measurements
```

## Design Decisions

- **Correctness before performance:** start with FP32 CPU/PyTorch references,
  then add mixed precision and optimization.
- **Row-major operator API:** linear projections use `Y = X Wᵀ` with cuBLAS
  column-major reinterpretation instead of explicit matrix-transpose buffers.
- **Persistent GPU storage:** model weights, KV caches, and scratch buffers are
  reused; this reduces allocation pressure but not synchronization or kernel cost.
- **Chunked prefill:** prompt chunks are processed as causal batches. Decode
  remains one token at a time.
- **Weight fusion:** QKV and Gate-Up weights are fused while loading to reduce
  launch and dispatch overhead.
- **Tied embeddings:** the embedding and LM-head matrices share one GPU buffer.

## Current Limitations

- Maximum context length is 128 tokens.
- Only greedy decoding is supported by the native engine.
- No continuous batching, paged attention, speculative decoding, or request queue.
- No sharded Safetensors loading.
- No quantized weight execution.
- BF16 storage is converted, but BF16 compute is not implemented.
- Native streaming stops at a callback decision; the C++ CLI is non-streaming.
- Performance varies substantially with GPU, CUDA toolkit, clock state, prompt,
  and precision.

## Tested Development Environment

| Item | Recorded environment |
|---|---|
| OS | Ubuntu 26.04.1 LTS |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| NVIDIA driver | 595.99.02 |
| CUDA Toolkit / `nvcc` | 12.4.131 |
| C++ compiler | GCC/G++ 15.2.0 |
| CMake | 4.2.3 |
| CUDA architecture | `sm_89` |
| Language standard | C++17 / CUDA C++17 |

`nvidia-smi` CUDA version information is driver capability information, not
necessarily the installed CUDA Toolkit version.

## Roadmap

- [x] CUDA operators and CPU/GPU correctness tests
- [x] FP32 RoPE, GQA, KV cache, linear, RMSNorm, and SwiGLU
- [x] Modular attention and decoder layers
- [x] Native Qwen2.5 Safetensors loading
- [x] 24-layer FP32 forward execution and Hugging Face cross-validation
- [x] FP16 execution
- [x] QKV and Gate-Up weight fusion
- [x] pybind11 bindings and chat example
- [x] Reproducible end-to-end benchmark automation
- [x] Batched prefill across 32–120 prompt tokens and chunk-size ablations
- [ ] CUDA Graph coverage beyond decode
- [ ] BF16 compute
- [ ] INT8/INT4 quantization
- [ ] Continuous batching and paged KV cache

## Development Log

Detailed milestones, profiling results, and implementation lessons are recorded
in [DEVLOG.md](DEVLOG.md).

## References

- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [NVIDIA CUDA documentation](https://docs.nvidia.com/cuda/)
- [NVIDIA cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [nlohmann/json — JSON for Modern C++](https://github.com/nlohmann/json)

---

*Last updated: 2026-12-15.*
