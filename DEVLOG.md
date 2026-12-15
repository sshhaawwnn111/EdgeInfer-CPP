# EdgeInfer-CPP — Development Log

> **Project:** Lightweight C++17 / CUDA LLM Inference Runtime  
> **Primary goal:** AI infrastructure / LLM inference systems; preserve a path toward GPU kernel and compiler optimization.  
> **Last updated:** 2026-12-15  
> **Evidence policy:** Results below are taken from terminal output shared during development. `PASS` applies **only to the tested configurations**. A proposed implementation or planned test is **not** marked complete.

## Environment and methodology

- **System:** Ubuntu 26.04.1 LTS (dual boot)
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU, approximately 6 GB VRAM (reported 6141 MiB)
- **NVIDIA driver:** 595.99.02 (`nvidia-smi`), reported CUDA driver capability 13.2
- **CUDA compiler:** `nvcc` 12.4.131; **C++ compiler:** GCC/G++ 15.2.0; **CMake:** 4.2.3
- **Build validation:** A CUDA vector-add executable successfully ran with `PASS`. This does not independently establish that *all* CUDA 12.4 / GCC 15.2 combinations are officially supported.
- **Numerical validation:** CPU references, custom PyTorch Layer 0 reference, full 24-layer native Hugging Face FP32 logits cross-check, and end-to-end FP16/FP32 greedy token parity checks (`EXACT MATCH`).
- **Benchmark scope:** Microbenchmarks (RMSNorm, `ncu` kernel counters), isolated C++ `benchmark_generate` sweeps, and head-to-head PyTorch Hugging Face (SDPA) vs. EdgeInfer-CPP evaluations (TTFT, decode-only TPS, end-to-end latency, VRAM footprint).

## Milestones

### M01 — CUDA development environment and first kernel (2026-11-14 to 11-15)

- **Core evidence:** `vector_add`: **PASS**; `rmsnorm`: **PASS**; RMSNorm FP32 CPU/GPU max absolute error **1.19209e-07** on `[rows=4, hidden=1024]`.
- **Architecture decision:** Start with a correctness-first CUDA kernel and explicit CPU/GPU memory transfers before adding model components.
- **Lesson:** `nvidia-smi` confirms driver access, but `nvcc` and actual kernel compilation/execution need separate checks; CUDA 12.4 with GCC 15.2 remains a support caveat.

### M02 — RMSNorm profiling and CUDA Graph measurement (2026-11-18 to 11-19)

Initial benchmark (CUDA Events; repeated ordinary launches):

| Rows | Hidden | Threads | Original latency (µs) | CUDA Graph run 1 (µs) | CUDA Graph run 2 (µs) |
|---:|---:|---:|---:|---:|---:|
| 4 | 1024 | 128 | 4.649 | 3.852 | 3.853 |
| 4 | 1024 | 256 | 3.543 | 2.729 | 2.729 |
| 4 | 1024 | 512 | 3.210 | 2.396 | 2.395 |
| 4 | 4096 | 128 | 12.211 | 11.506 | 11.504 |
| 4 | 4096 | 256 | 7.429 | 6.600 | 6.601 |
| 4 | 4096 | 512 | 5.166 | 4.374 | 4.375 |
| 256 | 1024 | 128 | 9.016 | 8.227 | 8.219 |
| 256 | 1024 | 256 | 8.812 | 7.998 | 7.999 |
| 256 | 1024 | 512 | 12.733 | 11.928 | 11.931 |
| 256 | 4096 | 128 | 27.023 | 26.185 | 26.201 |
| 256 | 4096 | 256 | 22.303 | 18.334 | 15.314 |
| 256 | 4096 | 512 | 23.567 | 16.120 | 16.122 |

- **Core evidence:** At `[4,1024,512]`, measured latency changed from **3.210 µs** (ordinary launches) to **2.395–2.396 µs** (Graph). At `[256,4096,256]`, Graph runs differed (**18.334 vs 15.314 µs**).
- **Architecture decision:** Compare repeated ordinary kernel launches with CUDA Graph replay to reduce repeated host submission effects in short-kernel timing.
- **Lesson:** A lower Graph-measured latency is **not** evidence that the RMSNorm kernel itself was optimized. GPU clocks, CPU submission and cache conditions can affect the benchmark; the best thread count is workload-dependent and not always settled by two runs.

### M03 — Qwen-style split-half RoPE kernel (2026-11-19 to 11-21)

- **Core evidence:** **18/18 Q/K test cases PASS** (tokens 1/4/17; start positions 0/7/1024; Q heads 14, KV heads 2; head dim 64). Largest observed max absolute error: **4.589558e-05** (K, 17 tokens, start pos 1024). All reported failures: **0**.
- **Architecture decision:** Implement Qwen-style split-half RoPE on FP32 Q/K, with separate head counts for GQA; compare against an independent double-precision CPU calculation.
- **Lesson:** Larger positions showed larger differences between GPU FP32 angle/trigonometry and CPU double-precision reference. Passing the configured tolerance is not proof of long-context numerical equivalence.

### M04 — Preallocated KV Cache (2026-11-21)

- **Core evidence:** `Prefill: PASS`; `Decode steps 0–2: PASS` (cache length 5→6→7); `Capacity check: PASS`; `Reset test: PASS`; overall **ALL PASS**.
- **Architecture decision:** Use a contiguous, preallocated single-layer KV cache with append and logical reset, initially FP32 and fixed capacity.
- **Lesson:** Avoid reallocating historical K/V on every token; tests verify behavior, not zero allocation throughout the **entire** runtime or production-scale paging/batching.

### M05 — GQA attention and RoPE→KV→GQA pipeline (2026-11-26)

- **Core evidence:** Standalone GQA Prefill max abs **1.78814e-07** and Decode **1.19209e-07**; both PASS. Integrated pipeline positions 0–4 **5/5 PASS**, max abs **1.78814e-07**.
- **Architecture decision:** Implement a correctness-first GQA kernel (14 query heads / 2 KV heads), causal masking and softmax; connect Q/K RoPE, cached K/V and attention output.
- **Lesson:** The initial “prefill” path processed tokens sequentially, **not** true parallel/batched prefill. The basic attention kernel supported only a small context (16 tokens), not production-scale LLM serving.

### M06 — RAII CUDA runtime, library APIs and CMake (2026-11-27 to 11-29)

- **Core evidence:** `CudaBuffer move`, `Prefill`, `Decode 0–2`, `Capacity check`, `Reset`, `Cache address stable`: **all PASS**. Modular `operator_integration_test` positions 0–4: **5/5 PASS**, max abs **1.78814e-07**.
- **Architecture decision:** Introduce move-only RAII `CudaBuffer`, reusable `KVCache`, public RoPE/GQA APIs, a static `edgeinfer` CUDA library and CMake/CTest test targets.
- **Lesson:** Separate library code from test `main()` files. Pointer stability shows the KV cache allocation was retained; it does not by itself measure all internal allocator operations or eliminate synchronization overhead.

### M07 — FP32 cuBLAS Linear Projection (2026-11-30)

- **Core evidence:** `3×5→7` max abs **3.72529e-09**, `4×896→896` **3.8147e-06**, `1×896→128` **1.90735e-06**; all PASS. CTest at that point: **2/2 PASS**.
- **Architecture decision:** Use cuBLAS SGEMM for `Y = X Wᵀ` with row-major tensors, reinterpreting storage to avoid an explicit transpose buffer; keep a reusable cuBLAS handle.
- **Lesson:** cuBLAS's column-major convention is a common source of silently wrong matrix products. Test non-square dimensions and validate against an independent CPU implementation. **No custom GEMM speedup was measured.**

### M08 — Attention Layer, Elementwise Kernels & Full Single-Layer Decoder Block (2026-11-30)
- **Core evidence:**
  - **Standalone Kernels:** RMSNorm (`max_abs=2.38419e-07`), Bias Add (`0`), SiLU×Up (`1.19209e-07`), Residual Add (`0`) — all PASS.
  - **Attention Sub-layer (with Q/K/V biases):** Positions 0–4 and cache reset PASS (`max_abs=1.63913e-07`).
  - **Full Decoder Block:** Composed pre-norm, Attention, residual, post-norm, SwiGLU MLP, and final residual; positions 0–4 (`5/5 PASS`, `max_abs=2.98023e-08`) and reset-and-reuse PASS.
- **Architecture decision:**
  - Chained `Q/K/V Linear → Bias → RoPE → KV Cache → GQA → O Linear` into an Attention module, then integrated SwiGLU MLP (`Gate/Up Linear → SiLU×Up → Down Linear`) with preallocated activation scratch buffers.
- **Lesson:**
  - Qwen2.5 requires biases on Q/K/V projections but omits them on O and MLP projections; synthetic tests without architecture-specific biases can give false confidence.
  - Low-magnitude synthetic weights can mask scaling bugs behind residual paths, making real-weight Layer 0 validation mandatory next.

### M09 — Real Qwen2.5-0.5B Layer 0 Weight Serialization & Custom PyTorch Numerical Baseline (2026-12-01)
- **Core evidence:**
  - **Weight Serialization & Memory Integrity:** Exported all 12 real Layer 0 tensors (`59,649,536 bytes` = `56.89 MiB` in FP32) and 5 token embeddings; **17/17** byte-for-byte H2D/D2H GPU round-trip tests passed.
  - **Layer 0 Numerical Parity (vs. Custom PyTorch Operator Pipeline):**

| Position | Max abs error | RMSE | Failures | Nonfinite | Result |
|---:|---:|---:|---:|---:|---|
| 0 | 9.536743e-07 | 1.580277e-07 | 0 | 0 | PASS |
| 1 | 1.952052e-06 | 5.802414e-07 | 0 | 0 | PASS |
| 2 | 3.665686e-06 | 7.650173e-07 | 0 | 0 | PASS |
| 3 | 1.287460e-05 | 1.414413e-06 | 0 | 0 | PASS |
| 4 | 7.152557e-06 | 7.012295e-07 | 0 | 0 | PASS |

  - **Test Suite Status:** **5/5** positions passed under hybrid tolerance checks (largest max abs error `1.287460e-05`, `0` failures/nonfinite); complete CTest suite passed (**7/7 PASS**, wall time `4.53 s`).
- **Architecture decision:**
  - Decoupled weight serialization from model execution by converting Safetensors tensors into flat, little-endian FP32 row-major `.bin` files accompanied by a shape manifest.
  - Built a standalone reference pipeline using low-level PyTorch tensor operations (rather than calling Hugging Face's native `forward()`) to validate real-weight Layer 0 math step-by-step before scaling to all 24 layers.
- **Lesson:**
  - **Data movement vs. numerical correctness:** Byte-exact H2D/D2H round-trips guarantee tensor layout and loading integrity, while element-wise error metrics (`max_abs`, `RMSE`) validate kernel math.
  - **Self-reference blind spot:** A custom PyTorch operator pipeline can share the exact same architectural assumption error as custom C++/CUDA code; cross-validating directly against native Hugging Face `forward()` outputs is required as the next verification gate.

### M10 — General N-Layer Decoder Stack & Official HF Cross-Validation (2026-12-02)
- **Core evidence:**
  - Generalized the decoder execution engine to support arbitrary depth ($N = 1$ to $24$ layers).
  - Cross-validated a 2-layer real-weight Qwen2.5 stack directly against native Hugging Face `forward()` outputs captured via PyTorch forward hooks, confirming multi-layer residual accumulation and KV cache propagation match official behavior.
- **Architecture decision:**
  - Implemented **ping-pong alternating activation buffers** (`buf_a`, `buf_b`) across layers so intermediate hidden states are overwritten in-place, keeping dynamic activation VRAM usage $O(1)$ regardless of layer depth.
  - Used forward hooks on native Hugging Face `Qwen2ForCausalLM` to extract exact intermediate layer outputs without relying on internal layer signatures that vary across `transformers` releases.
- **Lesson:**
  - **Scalability & runtime bottlenecks identified for next milestones:**
    - *Context & memory:* GQA kernel was initially capped at 16 tokens, and all layer weights remain resident on GPU without peak VRAM profiling yet.
    - *Execution overhead:* Default CUDA stream with per-layer host-device synchronization introduces dispatch overhead; partial CUDA failures mid-forward can leave per-layer KV cache lengths inconsistent without an explicit `reset()`.
    - *Test coverage:* Validation still needs longer sequences, boundary inputs, and full 24-layer + LM head integration.


### M11 — Codebase Refactoring, Tied Embeddings & Context Expansion (2026-12-04)
- **Core evidence:**
  - Refactored the monolithic codebase into modular CMake targets (`core`, `io`, `kernels`, `model`, `runtime`), cleanly decoupling public headers (`include/edgeinfer/`) from implementations (`src/`).
  - Expanded maximum supported context length from 16 to **128 tokens**.
  - Eliminated duplicate weight allocation by sharing the `embed_tokens` GPU buffer (`[151936, 896]`, ~544.6 MB in FP32) with the output LM head (`tie_word_embeddings=true`).
  - Re-ran full CTest suite and 24-layer numerical parity checks post-refactor with 0 regressions.
- **Architecture decision:**
  - Enforced strict separation of concerns across directory boundaries (`kernels/` for pure CUDA primitives, `model/` for transformer layer composition, `runtime/` for KV cache and execution orchestration) so upcoming optimizations (batched prefill, FP16, kernel fusion) can be swapped in without rewriting model logic.
  - Exploited Qwen2.5's `tie_word_embeddings=true` property via zero-copy device pointer aliasing (`lm_head_weight = embed_tokens_weight`), saving ~544.6 MB of VRAM on the 6 GB RTX 4050 Laptop GPU.
- **Lesson:**
  - Modularizing early before performance tuning isolates kernel-level changes from model orchestration, making ablation studies and regression testing significantly faster.
  - Weight tying is one of the highest-ROI memory optimizations for small-to-medium LLMs: because `vocab_size` (151,936) is large relative to `hidden_size` (896), the embedding/LM-head matrix accounts for ~27.6% of total model parameters (~136M out of ~494M).

### M12 — Long prompt test and Initial Benchmark (2026-12-05)
- **Core evidence:**
  - Prompt length: 32, 64, 120 + 8 auto-regressive token generation test passed.

#### Benchmark summary

Each run generated 8 tokens using FP32 with 5 timed repeats. The benchmark now reports prefill/first-token latency, decode-only latency, and full end-to-end latency separately.

| Prompt tokens | Model load (ms) | Median prefill + first-token (ms) | Mean decode latency, 7 tokens (ms) | Median decode latency (ms) | P95 decode latency (ms) | Decode-only TPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 879.407 | 395.295 | 89.174 | 89.196 | 89.292 | 78.479 |
| 64 | 886.845 | 813.491 | 93.726 | 93.732 | 93.969 | 74.681 |
| 120 | 865.722 | 1583.791 | 101.025 | 101.042 | 101.331 | 69.278 |

| Prompt tokens | Mean end-to-end (ms) | Median end-to-end (ms) | P95 end-to-end (ms) | End-to-end TPS |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 484.500 | 484.558 | 484.998 | 16.510 |
| 64 | 906.777 | 907.109 | 907.375 | 8.819 |
| 120 | 1686.069 | 1684.843 | 1690.852 | 4.748 |

| GPU memory measurement | MiB |
| --- | ---: |
| Free before model load | 5671 |
| Free after model load | 3617 |
| Free after generation trials | 3617 |
| Decrease during model load | 2054 |

- **Architecture decision:**
  - Moved application, benchmark, and test target definitions into their respective subdirectories’ `CMakeLists.txt` files, keeping the root `CMakeLists.txt` focused on shared configuration.
- **Lesson:**
  - Current prompt prefill is sequential, so total request latency increases linearly with prompt length (395.30 ms at 32 tokens vs. 1583.79 ms at 120 tokens).
  - Decode-only TPS measures the 7 tokens generated after prefill (~69.3–78.5 TPS). Because the first generated token is produced during prefill, this metric isolates pure autoregressive decoding speed; end-to-end TPS counts all 8 generated tokens and reflects full-request throughput.

### M13 — Nsight Systems Profiling (2026-12-05)

![M13 Nsight Systems profile](benchmarks/profiles/images/m13_nsys_profile.png)

- **Core evidence:**
  - Profiled end-to-end FP32 inference (`prompt_len=32`, `gen_len=8`, RTX 4050 Laptop GPU) using `nsys profile` (`benchmarks/profiles/edgeinfer_32.nsys-rep`).
  - **Execution Breakdown (39 total Decoder Forwards = 32 prompt + 7 decode steps):**
    - Each forward executes 24 Decoder layers, 192 cuBLAS GEMVs, 434 CUDA kernel launches, and ~49.8 `cudaDeviceSynchronize()` calls.
  - **CUDA API Bottlenecks (`cuda_api_sum`):**
    - `cudaDeviceSynchronize`: **419.82 ms (44.6%)** across **1,943 calls** (~2 calls per layer per token), serializing CPU-GPU execution.
    - `cudaMemcpy`: **305.23 ms (32.4%)** across **2,240 calls** (dominated by 299.85 ms Host-to-Device transfers including weight loading).
    - Runtime memory allocation churn: `cudaFree` **130.71 ms (13.9%, 687 calls)** and `cudaMalloc` **22.71 ms (2.4%, 685 calls)** occurring during the inference loop.
  - **GPU Kernel Breakdown (`cuda_gpu_kern_sum`):**
    - cuBLAS `gemv` kernels (`internal::gemvx` + `gemv2T_kernel_val`): **93.9%** of total GPU compute time (437.62 ms across 6,591 launches); the LM head (`[151936, 896]`) runs 39 times at **3.03 ms/call**, taking **118.07 ms (25.3%)** alone.
    - Custom CUDA kernels (`gqa`, `rmsnorm`, `bias`, `rope`, `residual`, `silu_mul`): **6.1%** combined (28.82 ms total).
- **Architecture decision:**
  - Established a hardware-level profiling baseline using Nsight Systems (`cuda_api_sum`, `cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`) to guide optimization priorities strictly by measured bottleneck share rather than intuition.
  - Planned to add `cudaProfilerStart()` / `cudaProfilerStop()` boundaries around `generate()` in future profiles to isolate pure inference runtime from one-time model weight loading.
- **Lesson:**
  - **Amdahl's Law in practice:** Hand-written CUDA kernels account for only **6.1%** of GPU compute time; micro-optimizing them first would yield negligible end-to-end speedup compared to eliminating 1,943 host-device synchronizations and 685 runtime `cudaMalloc`/`cudaFree` calls.
  - **Redundant LM Head projections during prefill:** Sequential prefill currently computes full 151,936-vocab logits for all 32 prompt tokens, even though only the final prompt token selects the first generated token. Skipping the first 31 LM head GEMVs and host-side argmaxes is an immediate, low-risk optimization (~94 ms saved on a 32-token prompt).
  - **Batched Prefill (`GEMV` $\rightarrow$ `GEMM`) is the primary compute bottleneck:** Processing prompt tokens one-by-one forces cuBLAS to dispatch memory-bandwidth-bound `GEMV` kernels instead of compute-efficient `GEMM` kernels, causing prefill latency to scale linearly with prompt length.
  - **Nsight Systems report import workaround:** `nsys profile` successfully collected the trace as `.qdstrm`, but automatic conversion failed with `The importer binary and its dependencies were not found`. Both Nsight Systems and Nsight Compute `QdstrmImporter` binaries were installed, so an importer path/version conflict was suspected. Running the Nsight Systems importer explicitly converted the trace successfully:
    ```bash
    /usr/lib/nsight-systems/host-linux-x64/QdstrmImporter \
        benchmarks/profiles/edgeinfer_32.qdstrm
    ```


### M14 — Skip Redundant Prefill LM Head & Isolate Inference Profiling (2026-12-05 to 12-07)
#### Nsight Profiling
![M14 Nsight Systems profile](benchmarks/profiles/images/m14_nsys_profile.png)
#### Benchmark summary

Each run generated 8 tokens using FP32 with 5 timed repeats. The benchmark reports prefill/first-token latency, decode-only latency, and full end-to-end latency separately.

| Prompt tokens | Model load (ms) | Median prefill + first-token (ms) | Mean decode, 7 tokens (ms) | Median decode (ms) | P95 decode (ms) | Decode-only TPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 906.252 | 291.559 | 88.832 | 88.847 | 89.256 | 78.788 |
| 64 | 861.626 | 590.014 | 93.323 | 93.368 | 93.850 | 74.972 |
| 120 | 901.838 | 1145.916 | 100.910 | 100.872 | 101.231 | 69.395 |

| Prompt tokens | Mean end-to-end (ms) | Median end-to-end (ms) | P95 end-to-end (ms) | End-to-end TPS |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 380.137 | 380.056 | 381.852 | 21.050 |
| 64 | 683.172 | 683.633 | 683.871 | 11.702 |
| 120 | 1247.281 | 1246.799 | 1251.407 | 6.416 |

| GPU memory measurement | MiB |
| --- | ---: |
| Free before model load | 5671 |
| Free after model load | 3617 |
| Free after generation trials | 3617 |
| Decrease during model load | 2054 |


- **Core evidence:**
  - **Benchmark (`benchmark_generate`, FP32, 8 generated tokens, 5 repeats, 15/15 PASS):**


  - **Nsight Systems (`prompt_len=32`, isolated inference capture):**
    - LM Head (`gemv2T_kernel_val`) dropped from **39 $\rightarrow$ 8 launches** (`118.07 ms -> 23.44 ms`); runtime `cudaMalloc`/`cudaFree` confirmed at **0 calls**.
    - Remaining bottleneck: `cudaDeviceSynchronize` accounts for **84.4% (315.87 ms, 1,907 calls)** of CUDA API time.
- **Architecture decision:**
  - Executed final RMSNorm, LM Head projection, and CPU `argmax` only on the final prompt token during prefill while updating KV caches for all tokens.
  - Added conditional `cudaProfilerStart()` / `cudaProfilerStop()` markers (`-DEDGEINFER_NSYS_CAPTURE=ON`) to isolate pure inference runtime from model loading.
- **Lesson:**
  - Eliminating non-final prefill logits cut prefill latency by **~27%** across all prompt lengths with zero accuracy loss.
  - With runtime allocations eliminated, per-layer `cudaDeviceSynchronize()` calls are now the primary host-side bottleneck to remove next.

### M15 — Configurable Chunked Prefill (`GEMV` $\rightarrow$ `GEMM`) (2026-12-08)

#### Nsight Profiling
![M15 Nsight Systems batch prefill profile](benchmarks/profiles/images/m15_nsys_profile.png)

#### Benchmark summary

Each run generated 8 tokens using FP32 with 5 timed repeats. Prompt embeddings were prefetched in chunks of 16 tokens; all trials passed end-to-end correctness.

| Prompt tokens | Model load (ms) | Median prefill + first-token (ms) | Mean decode, 7 tokens (ms) | Median decode (ms) | P95 decode (ms) | Decode-only TPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 901.044 | 29.120 | 89.007 | 89.061 | 89.295 | 78.598 |
| 64 | 869.488 | 56.881 | 93.230 | 93.266 | 93.485 | 75.054 |
| 120 | 955.351 | 112.335 | 101.199 | 101.012 | 102.029 | 69.299 |

| Prompt tokens | Mean end-to-end (ms) | Median end-to-end (ms) | P95 end-to-end (ms) | End-to-end TPS |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 118.229 | 118.341 | 118.584 | 67.601 |
| 64 | 150.167 | 150.115 | 150.272 | 53.292 |
| 120 | 213.565 | 213.539 | 213.821 | 37.464 |

| GPU memory measurement | MiB |
| --- | ---: |
| Free before model load | 5671 |
| Free after model load | 3585 |
| Free after generation trials | 3585 |
| Decrease during model load | 2086 |

- **Core evidence:**
  - **Benchmark (`benchmark_generate`, FP32, 8 generated tokens, 5 repeats, 15/15 PASS):**
    - Prompt lengths **32, 64, and 120** all completed correctly.
    - Median prefill + first-token latency: **29.120 ms**, **56.881 ms**, and **112.335 ms**, respectively.
    - Median end-to-end latency: **118.341 ms**, **150.115 ms**, and **213.539 ms**, respectively.
  - **Compared with M14 measurements:**
    - Median prefill + first-token latency decreased by **90.0%** (32 tokens), **90.4%** (64), and **90.2%** (120).
    - Median end-to-end latency decreased by **68.9%** (32 tokens), **78.0%** (64), and **82.9%** (120).
- **Architecture decision:**
  - Added causal multi-token attention and batched projection/normalization/MLP paths. `TransformerModel::prefill` splits prompt embeddings into chunks of up to 16 tokens, processes each chunk through all decoder layers, and advances each layer's KV cache before processing the next chunk.
  - The inference engine computes the LM Head only for the last prompt hidden state; generated tokens continue through the existing single-token decode path.
- **Lesson:**
  - Chunked batch prefill changes prompt processing from repeated single-token GEMV-style work to multi-token GEMM work, substantially reducing measured prompt latency while preserving end-to-end correctness on the 32-, 64-, and 120-token references.
  - Decode latency remained close to the M14 baseline; the observed end-to-end improvement comes primarily from faster prompt prefill, not a faster autoregressive decode path.
  - Eliminating the remaining 467 per-layer `cudaDeviceSynchronize()` calls is now the highest-leverage host-side optimization.
- **Reproduce:**
  ```bash
  ./build/benchmarks/benchmark_generate \
      models/qwen2.5-0.5b \
      data/qwen2.5-0.5b/long_context/32 5

  ./build/benchmarks/benchmark_generate \
      models/qwen2.5-0.5b \
      data/qwen2.5-0.5b/long_context/64 5

  ./build/benchmarks/benchmark_generate \
      models/qwen2.5-0.5b \
      data/qwen2.5-0.5b/long_context/120 5
  ```
  - GPU: RTX 4050 Laptop GPU. Precision: FP32. Chunk size: 16 tokens. CUDA/library versions and commit SHA: not recorded with these runs.

#### Prefill chunk-size sweep

The benchmark was repeated with maximum prefill chunk sizes of 32, 64, and 128 tokens. Each setting was tested with prompt lengths 32, 64, and 120; each configuration generated 8 tokens over 5 timed repeats. All **45/45 trials passed correctness**.

| Max prefill tokens | Prompt tokens | Model load (ms) | Median prefill + first-token (ms) | Mean decode, 7 tokens (ms) | Median decode (ms) | P95 decode (ms) | Mean end-to-end (ms) | Median end-to-end (ms) | P95 end-to-end (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32 | 866.028 | 15.024 | 89.984 | 88.952 | 94.466 | 105.248 | 104.017 | 110.724 |
| 32 | 64 | 913.512 | 26.985 | 94.106 | 93.442 | 96.072 | 121.286 | 120.793 | 123.795 |
| 32 | 120 | 916.186 | 54.432 | 101.302 | 101.179 | 101.730 | 155.600 | 155.778 | 156.170 |
| 64 | 32 | 877.730 | 15.405 | 89.545 | 89.094 | 91.148 | 105.141 | 104.393 | 107.473 |
| 64 | 64 | 880.217 | 17.243 | 93.484 | 93.425 | 93.736 | 110.857 | 110.859 | 110.984 |
| 64 | 120 | 902.531 | 34.941 | 101.555 | 101.560 | 101.993 | 136.837 | 136.690 | 137.949 |
| 128 | 32 | 906.196 | 14.841 | 89.937 | 89.932 | 90.642 | 105.023 | 104.807 | 106.377 |
| 128 | 64 | 920.084 | 17.897 | 93.335 | 93.263 | 93.662 | 111.139 | 111.127 | 111.441 |
| 128 | 120 | 981.298 | 27.133 | 101.952 | 101.897 | 102.438 | 129.103 | 129.062 | 129.697 |

| Max prefill tokens | Prompt tokens | Decode-only TPS | End-to-end TPS |
| ---: | ---: | ---: | ---: |
| 32 | 32 | 78.694 | 76.911 |
| 32 | 64 | 74.912 | 66.229 |
| 32 | 120 | 69.184 | 51.355 |
| 64 | 32 | 78.569 | 76.634 |
| 64 | 64 | 74.927 | 72.164 |
| 64 | 120 | 68.925 | 58.527 |
| 128 | 32 | 77.836 | 76.330 |
| 128 | 64 | 75.056 | 71.990 |
| 128 | 120 | 68.697 | 61.986 |

| Max prefill tokens | GPU free before load (MiB) | GPU free after load/runs (MiB) | Free-memory decrease on load (MiB) |
| ---: | ---: | ---: | ---: |
| 32 | 5671 | 3553 | 2118 |
| 64 | 5671 | 3481 | 2190 |
| 128 | 5671 | 3233 | 2438 |


- **Sweep result:**
  - For a 120-token prompt, median prefill + first-token latency fell from **54.432 ms** at chunk 32 to **34.941 ms** at chunk 64 and **27.133 ms** at chunk 128.
  - Larger chunks also used more GPU memory at model load: free-memory decrease rose from **2118 MiB** (chunk 32) to **2190 MiB** (chunk 64) and **2438 MiB** (chunk 128). This is whole-model load delta, not an isolated measurement of scratch-buffer memory.
  - Decode latency stayed broadly similar across chunk settings; chunk size primarily trades prefill latency against memory use.
- **Reproduce:**
  - Run `benchmark_generate` with prompt directories `long_context/32`, `long_context/64`, and `long_context/120`, 5 repeats, rebuilding/configuring the benchmark for each listed `MAX_PREFILL_TOKENS` value (32, 64, or 128).
  - GPU: RTX 4050 Laptop GPU. Precision: FP32. CUDA/library versions and commit SHA: not recorded with these runs.


### M16 — Identify Memory-Bound Decode Stage and next optimization (2026-12-09)
Turns out the synchronization isn't the problem, from nsight systems GUI, GPU is now compute bound, so reducing synchronization is not going to help much.

#### Nsight Compute: Decode GEMV bandwidth and occupancy

The Nsight Systems GUI showed that the profiled workload was no longer dominated by synchronization. A follow-up Nsight Compute run profiled cuBLAS GEMV kernels during generation:

```bash
sudo ncu --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed \
  --kernel-name regex:gemv --launch-skip 2 --launch-count 2 \
  ./build/benchmarks/benchmark_generate \
  models/qwen2.5-0.5b \
  data/qwen2.5-0.5b/long_context/32 1
```

- **Run result:** 32-token prompt, 16-token maximum prefill chunk, 8 generated tokens, 1 repeat; correctness passed. Prefill + first token took **35.704 ms**, decode (7 tokens) took **122.335 ms**, and end-to-end took **158.105 ms**. Decode-only throughput was **57.220 tokens/s**.
- **Profiled kernel:** `gemv2T_kernel_val`, grid `(18992, 1, 1)`, block `(128, 1, 1)`, GPU CC 8.9. The two profiled launches reported **97.31% / 97.37% DRAM throughput** and **25.29% / 25.17% SM throughput**, respectively. This is strong evidence that these GEMV launches are bandwidth-limited; it does not imply every kernel or generation phase has the same bottleneck.
- **Other projection samples noted during profiling:** a larger projection sample reported **79.91% DRAM / 17.77% SM throughput**, grid `(224, 1, 1)` with block `(8, 4, 1)`. Two smaller projection samples reported **39.33% / 11.35%** and **37.93% / 10.98%** (DRAM / SM), each with grid `(8, 1, 1)` and block `(32, 16, 1)`. The exact launch-to-layer mapping was not recorded, so these are treated as representative samples rather than measurements for every layer.
- **Interpretation:** the large projection sample is consistent with a memory-bandwidth bottleneck. An 8-block grid can use at most 8 SMs concurrently, below the RTX 4050 Laptop GPU's 20 SMs; this limits available parallelism and can contribute to the lower measured throughput in the small-projection samples.
- **Optimization candidates (not yet implemented or benchmarked):**
  1. Evaluate FP16 weights and GEMV/GEMM paths to reduce weight traffic; measure accuracy and end-to-end speed rather than assuming a 2x gain.
  2. Evaluate QKV and gate/up weight fusion to combine small projections, increase available parallelism, and reduce kernel launches.
  3. Evaluate CUDA Graph capture for the decode loop to reduce CPU launch overhead, particularly if faster kernels make dispatch overhead more significant.
- **Takeaway:** prioritize data movement and small-grid utilization for decode GEMV work; reducing synchronization alone is unlikely to address these measured kernel bottlenecks. Prefill and decode can have different bottlenecks, so profile them separately.



### M17 — FP16 Mixed-Precision Inference & Tensor Core Acceleration (2026-12-10)

#### FP32 Decode Profiling Baseline (M16)

The FP32 profiling results below motivated the FP16 experiment. They are baseline observations from M16, not measurements of the FP16 run:

- **Nsight Systems:** after removing per-attention-layer synchronization, sync calls fell **46.3%** (`467 -> 251`), while the GPU kernel timeline remained **99.0% saturated** with no host-induced execution bubbles. GEMV kernels accounted for **71.3%** of GPU kernel time; batched prefill GEMM accounted for **20.5%**.
- **Nsight Compute, decode LM Head:** `gemv2T_kernel_val` reached **97.31%–97.37%** of peak sustained DRAM throughput while SM throughput was **25.17%–25.29%**.
- **Nsight Compute, decoder projections:** the sampled large projection reached **79.91% DRAM / 17.77% SM throughput**. The sampled small KV projection launches used an 8-block grid on a 20-SM RTX 4050 Laptop GPU, with **37.93%–39.33% DRAM / 10.98%–11.35% SM throughput**; limited grid parallelism is a plausible contributor, not a per-layer measurement.
- **Whole-pipeline estimate:** streaming about **1.98 GB** of FP32 weights per decode token at roughly **12.7 ms/token** implies about **156 GB/s**, or **81.2%** of the GPU's stated 192 GB/s peak. This estimate and the kernel counters indicate that reducing weight traffic was a promising direction; they do not prove every decode kernel is bandwidth-bound.
- **Decision and lesson:** because GPU work was already saturated, removing more host synchronization was unlikely to yield a large gain. FP16 was evaluated to reduce weight traffic, while QKV/Gate-Up fusion remained a future candidate for increasing parallelism in small projections.

Reproduce the FP32 Nsight Compute sample:

```bash
sudo $(which ncu) \
  --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed \
  --kernel-name-base demangled \
  --kernel-name regex:gemvx \
  --launch-skip 50 --launch-count 3 \
  ./build/benchmarks/benchmark_generate \
    models/qwen2.5-0.5b \
    data/qwen2.5-0.5b/long_context/32 \
    1
```

#### Nsight Profiling

![alt text](benchmarks/profiles/images/m17_nsys_profile.png)

Profile the FP16 generation run, import the Qdstrm trace as a workaround, then collect CUDA API, GPU kernel, and GPU memory summaries:

```bash
nsys profile \
  --trace=cuda,nvtx,cublas \
  --capture-range=cudaProfilerApi \
  --sample=none \
  --force-overwrite=true \
  --output=benchmarks/profiles/edgeinfer_fp16_32 \
  ./build/benchmarks/benchmark_generate \
    models/qwen2.5-0.5b \
    data/qwen2.5-0.5b/long_context/32 \
    1 fp16

/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter \
  benchmarks/profiles/edgeinfer_fp16_32.qdstrm

nsys stats \
  --report cuda_api_sum \
  --report cuda_gpu_kern_sum \
  --report cuda_gpu_mem_time_sum \
  benchmarks/profiles/edgeinfer_fp16_32.nsys-rep
```

-**Benchmark summary**

Each run used a maximum prefill chunk size of 16, generated 8 tokens over 5 timed repeats, and passed generation correctness. All **15/15 trials passed** across prompt lengths 32, 64, and 120.

| Prompt tokens | Model load (ms) | Median prefill + first-token (ms) | Mean decode, 7 tokens (ms) | Median decode (ms) | P95 decode (ms) | Decode-only TPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1820.858 | 14.280 | 55.912 | 55.600 | 59.785 | 125.900 |
| 64 | 1740.749 | 26.265 | 58.772 | 56.427 | 67.572 | 124.053 |
| 120 | 1776.340 | 55.082 | 64.447 | 64.142 | 65.326 | 109.132 |

| Prompt tokens | Mean end-to-end (ms) | Median end-to-end (ms) | P95 end-to-end (ms) | End-to-end TPS |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 69.993 | 69.950 | 75.328 | 114.368 |
| 64 | 86.875 | 82.700 | 98.154 | 96.735 |
| 120 | 119.676 | 119.711 | 120.514 | 66.827 |

| Prompt tokens | GPU free before model load (MiB) | GPU free after model load (MiB) | GPU free after runs (MiB) | Decrease during model load (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 5670.938 | 4568.938 | 4562.938 | 1102.000 |
| 64 | 5671.000 | 4569.000 | 4563.000 | 1102.000 |
| 120 | 5671.000 | 4569.000 | 4563.000 | 1102.000 |

- **Core evidence:**
  - For the 32-token prompt, compared with the recorded FP32 baseline, FP16 used **47.2% less GPU memory**, delivered **1.58x decode-only TPS**, and reduced median prefill + first-token latency by **2.04x**.
- **Architecture decision:**
  - Use FP16 (`__half`) for model weights, activations, KV cache, embeddings, and LM Head output; retain FP32 accumulation in cuBLAS GEMV/GEMM and FP32 arithmetic/reductions in the custom operators. Greedy generated IDs matched the reference in all benchmark trials.
- **Pitfall / lesson:**
  - Model load took **1740.749–1820.858 ms** because FP32 weight files are converted to FP16 during loading. Startup cost is separate from measured generation latency and remains a potential optimization.
- **Reproduce:**
  ```bash
  ./build/benchmarks/benchmark_generate \
    models/qwen2.5-0.5b \
    data/qwen2.5-0.5b/long_context/32 \
    5 fp16

  ./build/benchmarks/benchmark_generate \
    models/qwen2.5-0.5b \
    data/qwen2.5-0.5b/long_context/64 \
    5 fp16

  ./build/benchmarks/benchmark_generate \
    models/qwen2.5-0.5b \
    data/qwen2.5-0.5b/long_context/120 \
    5 fp16
  ```
  GPU: RTX 4050 Laptop GPU. Precision: FP16 mixed precision. CUDA/library versions and commit SHA: not recorded.


### M18 — Unified Decode/Prefill Dispatch & FP16 Context-Length Benchmarks (2026-12-12)

#### Nsight Profiling

![alt text](benchmarks/profiles/images/m18_nsys_profile.png)

**Benchmark summary**

All runs used FP16, a maximum prefill chunk size of 16, 8 generated tokens, and 5 repeats. All **15/15 trials passed** generation correctness.

| Prompt tokens | Model load (ms) | Median prefill + first-token (ms) | Mean decode, 7 tokens (ms) | Median decode (ms) | P95 decode (ms) | Decode-only TPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2161.667 | 13.743 | 53.479 | 52.343 | 56.842 | 133.732 |
| 64 | 2192.753 | 26.938 | 59.049 | 58.976 | 65.359 | 118.692 |
| 120 | 2148.428 | 54.756 | 63.486 | 62.683 | 66.186 | 111.673 |

| Prompt tokens | Mean end-to-end (ms) | Median end-to-end (ms) | P95 end-to-end (ms) | End-to-end TPS |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 67.253 | 66.095 | 71.151 | 121.039 |
| 64 | 86.148 | 84.821 | 95.699 | 94.317 |
| 120 | 119.786 | 117.447 | 128.772 | 68.116 |

| Prompt tokens | GPU free before model load (MiB) | GPU free after model load (MiB) | GPU free after runs (MiB) | Decrease during model load (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 5642.188 | 4588.188 | 4582.188 | 1054.000 |
| 64 | 5642.188 | 4588.188 | 4582.188 | 1054.000 |
| 120 | 5642.188 | 4588.188 | 4582.188 | 1054.000 |

- **Core evidence:**
  - **End-to-End & Memory:** Compared with M17 unfused FP16, short-prompt (`32`) decode-only TPS increased by **+6.2%** (`125.900 -> 133.732 TPS`), end-to-end TPS rose to **121.039 TPS**, and model load VRAM footprint dropped by **48 MiB** (`1102 -> 1054 MiB`) after removing duplicate intermediate buffers.
  - **Nsight Systems (`edgeinfer_weight_fuse_32.nsys-rep`, `prompt_len=32`):** Total CUDA kernel launches reduced to **2,872** (`2,504` `cudaLaunchKernel` + `368` `cuLaunchKernel`, `8.40 ms` host launch time), eliminating 72 per-step projection launches across the 24 layers.
  - **Nsight Compute (`ncu`) Hardware Verification (Decode `M=1`):**
    - Fused $W_{QKV}$ (`[1152, 896]`): Grid expanded from `(32, 1, 1)` (unfused $W_K/W_V$) to **`(288, 1, 1)`**, raising DRAM throughput from **23.0%–23.5%** to **52.29%–53.22%** (SM throughput `31.28%–31.76%`).
    - Fused $W_{\text{gate-up}}$ (`[9728, 896]`): Reached **93.13% DRAM throughput** vs. **22.08% SM throughput** (`Grid (8, 38, 1)`), confirming large decode projections remain strictly memory-bandwidth-bound near RTX 4050's 192 GB/s peak.
- **Architecture decision:**
  - Unified separate prefill and decode execution pipelines into a single `forward(..., tokens, is_decode)` codepath (treating decode as `tokens=1` without causal masking) and retired legacy unfused projection paths.
  - Concatenated $W_Q, W_K, W_V$ (and their biases) into contiguous $W_{QKV}$ (`[1152, 896]`) and $W_{\text{gate}}, W_{\text{up}}$ into $W_{\text{gate-up}}$ (`[9728, 896]`) at model load time.
- **Lesson:**
  - Weight fusion eliminates SM under-occupancy (wave quantization) on small $W_K/W_V$ matrices and cuts 72 kernel launches per forward pass, but yields moderate end-to-end decode gains (~2%–6%) because total FP16 weight bytes streamed from VRAM remain unchanged under a memory-bandwidth-bound regime (89%–93% DRAM utilization vs. 22%–38% SM utilization).
  - Breaking through the 93% FP16 DRAM ceiling requires reducing weight bytes directly via **W4A16 (INT4 weight-only quantization)**, while eliminating remaining host launch gaps (`2,504` launches) can be addressed via **CUDA Graph** capture on the unified `tokens=1` decode path.
- **Reproduce:**
```bash
./build/benchmarks/benchmark_generate models/qwen2.5-0.5b data/qwen2.5-0.5b/long_context/32 5 fp16
./build/benchmarks/benchmark_generate models/qwen2.5-0.5b data/qwen2.5-0.5b/long_context/64 5 fp16
./build/benchmarks/benchmark_generate models/qwen2.5-0.5b data/qwen2.5-0.5b/long_context/120 5 fp16

sudo $(which ncu) \
  --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed \
  --kernel-name-base demangled \
  --kernel-name "regex:gemm|gemv" \
  --launch-skip 200 --launch-count 6 \
  ./build/benchmarks/benchmark_generate models/qwen2.5-0.5b data/qwen2.5-0.5b/long_context/32 1 fp16

```
  GPU: RTX 4050 Laptop GPU. Precision: FP16 mixed precision. CUDA/library versions and commit SHA: not recorded.


### M19 — CUDA Graph Decode & FP16 Context-Length Benchmarks (2026-12-13)

#### Nsight Profiling

![alt text](benchmarks/profiles/images/m19_nsys_profile.png)


**Benchmark summary**

All runs used FP16, a maximum prefill chunk size of 16, 8 generated tokens, and 5 repeats. All **15/15 trials passed** generation correctness.

| Prompt tokens | Model load (ms) | Median prefill + first-token (ms) | Mean decode, 7 tokens (ms) | Median decode (ms) | P95 decode (ms) | Decode-only TPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2154.728 | 13.173 | 50.464 | 50.803 | 51.813 | 137.786 |
| 64 | 2146.874 | 23.801 | 54.668 | 52.792 | 62.342 | 132.596 |
| 120 | 2124.127 | 50.577 | 60.136 | 60.156 | 60.185 | 116.364 |

| Prompt tokens | Mean end-to-end (ms) | Median end-to-end (ms) | P95 end-to-end (ms) | End-to-end TPS |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 63.557 | 64.999 | 65.147 | 123.079 |
| 64 | 79.727 | 76.590 | 90.944 | 104.452 |
| 120 | 110.979 | 110.744 | 112.004 | 72.239 |

| Prompt tokens | GPU free before model load (MiB) | GPU free after model load (MiB) | GPU free after runs (MiB) | Decrease during model load (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 5671.000 | 4617.000 | 4607.000 | 1054.000 |
| 64 | 5671.000 | 4617.000 | 4607.000 | 1054.000 |
| 120 | 5671.000 | 4617.000 | 4607.000 | 1054.000 |

- **Core evidence:**
  - **End-to-End & Decode Throughput:** Compared with M18 (fused FP16 without Graph), median decode latency dropped across all prompt lengths (`52.343 -> 50.803 ms` at 32 tokens, `58.976 -> 52.792 ms` at 64 tokens, `62.683 -> 60.156 ms` at 120 tokens), lifting decode-only TPS to **137.786 TPS** (`prompt=32`) and **132.596 TPS** (`prompt=64`, **+11.7%**), with 120-token decode jitter tightening to within **0.11 ms** across all 5 trials (`60.079–60.185 ms`).
  - **Nsight Systems Verification (`edgeinfer_graph_32.nsys-rep`, `prompt_len=32`, `gen_len=8`):**
    - Host `cudaLaunchKernel` calls dropped by **80.5%** (`2,504 -> 488 calls`, `7.36 ms -> 1.43 ms`), replaced by **7 `cudaGraphLaunch` calls** (`0.49 ms` total)—one single graph launch per generated token covering all 24 decoder layers.
    - Host `cudaDeviceSynchronize` calls fell from **251 $\rightarrow$ 35** and `cudaMemcpy` calls fell from **479 $\rightarrow$ 136**, while dynamic per-step `pos` and `kv_len` updates required only **7 async H2D scalar copies** (`407 ns` average).
  - **Memory Footprint:** Maintained the **1,054 MiB** model load footprint with zero additional workspace memory overhead.
- **Architecture decision:**
  - Captured the entire 24-layer decode forward stack (`tokens == 1`) into a reusable `cudaGraphExec_t` on the first decode step via stream capture, keeping prefill (`tokens > 1`) on the standard chunked execution path.
  - Stored step-varying `pos` and `kv_len` scalars in fixed device memory (`d_pos`, `d_kv_len`) updated asynchronously before each `cudaGraphLaunch`, allowing both eager capture and graph replay to share identical device-pointer kernels.
  - Excluded final RMSNorm, LM Head, and host `argmax` from the captured graph boundary to avoid `cudaMemcpyDeviceToHost` synchronization restrictions inside CUDA Graph capture.
- **Lesson:**
  - Once FP16 and weight fusion shrink individual kernel runtimes to single-digit microseconds, CUDA Graph capture effectively eliminates host-side dispatch gaps and scheduling variance across multi-layer decode loops.
  - With host orchestration overhead reduced to minimal levels and FP16 memory bandwidth saturated (~89%–93% DRAM utilization), further major decode speedups require reducing weight bytes directly via **W4A16 (INT4 weight-only quantization)**.
- **Reproduce:**
```bash
./build/benchmarks/benchmark_generate models/qwen2.5-0.5b data/qwen2.5-0.5b/long_context/32 5 fp16
./build/benchmarks/benchmark_generate models/qwen2.5-0.5b data/qwen2.5-0.5b/long_context/64 5 fp16
./build/benchmarks/benchmark_generate models/qwen2.5-0.5b data/qwen2.5-0.5b/long_context/120 5 fp16

nsys profile \
  --trace=cuda,nvtx,cublas \
  --capture-range=cudaProfilerApi \
  --sample=none \
  --force-overwrite=true \
  --output=benchmarks/profiles/edgeinfer_graph_32 \
  ./build/benchmarks/benchmark_generate \
    models/qwen2.5-0.5b \
    data/qwen2.5-0.5b/long_context/32 \
    1 fp16

```
  GPU: RTX 4050 Laptop GPU. Precision: FP16 mixed precision. CUDA/library versions and commit SHA: not recorded.



### M20 — Native C++ Safetensors Loading (2026-12-13)

- **Core evidence:**
  - Added direct Safetensors loading for BF16, F16 and F32 storage into the FP16 or FP32 compute-weight paths, parsing dtype, shape and data offsets and fusing QKV / Gate-Up at load time.
  - The local `Qwen/Qwen2.5-0.5B-Instruct` file has 290 BF16 tensors; direct one-token generation from `models/qwen2.5-0.5b` completed in both FP16 and FP32 modes, returning token `1101`.
  - Fixture coverage for all BF16/F16/F32-to-FP16/FP32 conversions, direct matching-dtype reads, missing names and shape mismatch passed. After removing `.bin`-dependent tests, full CTest suite: **9/9 PASS** (11.12 s).
- **Architecture decision:**
  - Parse the Safetensors JSON header with the vendored `nlohmann/json.hpp`, load the single model file directly, and remove the legacy `.bin` model-weight import/export path.
- **Lesson:**
  - A successful generation smoke test proves the direct loading path executes end-to-end, not FP16 numerical parity or a model-load speedup; direct-loader model-load timing has not been measured.
- **Reproduce:**
```bash
./build/benchmarks/benchmark_generate \
  models/qwen2.5-0.5b \
  data/qwen2.5-0.5b/long_context/32 \
  5 fp16
```

### M21 — Python Bindings (`pybind11`) & Streaming Text Generation (2026-12-14)
- **Core evidence:**
  - **End-to-End Python CLI (`examples/chat_demo.py`, FP16, RTX 4050 Laptop GPU):**
    - Chinese prompt (`"用一句話介紹你自己"`, 25 prompt tokens): Generated **18 tokens** (auto-stopped at EOS) at **107.4–119.9 Stream Decode TPS**, total end-to-end latency **269.68 ms**; non-streaming `generate_with_timing` achieved **131.1 Decode-only TPS** (matching native C++ benchmark throughput with negligible binding overhead).
    - English prompt (`"Hi, who are you?"`, 26 prompt tokens): Generated **35 tokens** at **119.9 Stream Decode TPS**, end-to-end latency **402.83 ms**.
  - **Build & Runtime Integration:**
    - Compiled C++/CUDA static library (`libedgeinfer.a`) and `python/bindings.cpp` into a single native CPython extension module (`edgeinfer.cpython-314-x86_64-linux-gnu.so`).
    - Verified automatic local vs. Hugging Face Hub tokenizer resolution (`Qwen/Qwen2.5-0.5B-Instruct`) without requiring manual weight/vocab bundling.
- **Architecture decision:**
  - **Zero-Copy Language Boundary (`pybind11`):** Exposed `InferenceEngine`, `Precision` (`FP16`/`FP32`), `GenerationTimings`, and `GenerationResult` directly in C++, releasing the Python GIL (`py::gil_scoped_release`) during GPU execution so host threads are never blocked by CUDA graph/kernel launches.
  - **Callback-Driven Streaming (`generate_stream`):** Added `InferenceEngine::generate_stream(..., std::function<bool(int)> on_token)` using `<pybind11/functional.h>`. Inside the decode loop, the C++ runtime briefly re-acquires the GIL (`py::gil_scoped_acquire`) per generated token to invoke the Python callback, enabling real-time terminal output (`flush=True`) and immediate early-exit (`return False`) upon hitting `eos_token_id`.
  - **$O(1)$ Sliding-Window UTF-8 Decoding:** Replaced full-sequence `tokenizer.decode(generated_ids)` ($O(N^2)$ cumulative overhead) with a small sliding token window that buffers incomplete multi-byte UTF-8 characters (`\ufffd`) until subsequent tokens complete the glyph.
- **Lesson:**
  - **Streaming Overhead vs. Pure Engine Throughput:** Per-token GIL acquire/release cycles, Python detokenization, and terminal `flush=True` I/O add ~1.0–1.5 ms/token overhead (~131 TPS pure C++ decode $\rightarrow$ ~110–120 TPS streaming decode), while early EOS termination cuts total response latency nearly in half for concise answers.
  - **Multi-byte BPE Boundary Handling:** Decoding individual BPE token IDs in isolation corrupts multi-byte CJK characters into replacement glyphs (`\ufffd`); a sliding window holding only unresolved trailing tokens preserves $O(N)$ linear decoding complexity without character corruption.
- **Reproduce:**

  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
  python3 examples/chat_demo.py \
    --model models/qwen2.5-0.5b \
    --prompt "用一句話介紹你自己" \
    --max-new-tokens 64
  ```


### M22 — Head-to-Head Benchmark Suite vs. PyTorch Hugging Face (2026-12-15)
- **Core evidence:**
  - Evaluated `EdgeInfer-CPP` (non-streaming `generate_with_timing`) against official Hugging Face `transformers` (`AutoModelForCausalLM`, default `SDPA` attention, greedy decoding) on NVIDIA GeForce RTX 4050 Laptop GPU (`benchmarks/compare_pytorch.py --suite --repeats 5`):

#### 1. Headline Comparison (`FP16`, `max_prefill_tokens=128`)

| Prompt / Gen Tokens | Engine | TTFT (ms) | Decode (ms) | End-to-End (ms) | Decode TPS | VRAM (MiB) | Greedy Parity |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 32 / 64 | PyTorch HF (SDPA) | 11.47 | 713.71 | 724.93 | 88.27 | 992 | Baseline |
| **32 / 64** | **EdgeInfer-CPP** | **7.51 (1.53x)** | **469.10 (1.52x)** | **476.64 (1.52x)** | **134.30** | 1212 | **64/64 EXACT** |
| 64 / 64 | PyTorch HF (SDPA) | 11.21 | 648.05 | 659.34 | 97.21 | 992 | Baseline |
| **64 / 64** | **EdgeInfer-CPP** | **9.62 (1.17x)** | **507.69 (1.28x)** | **517.44 (1.27x)** | **124.09** | 1212 | **64/64 EXACT** |
| 120 / 8 | PyTorch HF (SDPA) | 12.67 | 79.48 | 92.55 | 88.07 | 992 | Baseline |
| **120 / 8** | **EdgeInfer-CPP** | **15.26 (0.83x)** | **60.22 (1.32x)** | **75.50 (1.23x)** | **116.25** | 1212 | **8/8 EXACT** |

#### 2. Chunked Prefill Ablation (`prompt_len=64, max_new_tokens=64, FP16`)

| `max_prefill_tokens` | Prefill Chunks | TTFT (ms) | vs. PyTorch SDPA | Decode TPS | VRAM (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `16` | 4 | 23.72 | 0.47x | 124.13 | 1050 |
| `32` | 2 | 14.13 | 0.79x | 124.02 | 1068 |
| `64` | 1 | 9.69 | 1.16x | 123.98 | 1102 |
| `128` | 1 | 9.63 | 1.16x | 124.07 | 1212 |

#### 3. Precision Scaling (`prompt_len=32, max_new_tokens=64, max_prefill=64`)

| Engine | Precision | TTFT (ms) | Decode TPS | End-to-End (ms) | VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch HF (SDPA) | FP32 | 15.61 | 75.41 | 851.30 | 2000 |
| **EdgeInfer-CPP** | **FP32** | **13.76** | **79.47** | **806.62** | **2156** |
| PyTorch HF (SDPA) | FP16 | 11.47 | 88.27 | 724.93 | 992 |
| **EdgeInfer-CPP** | **FP16** | **7.51** | **134.30** | **476.64** | **1212** |

- **Architecture decision:**
  - Standardized apples-to-apples non-streaming benchmarking (`eos_token_id=None`, isolated VRAM cleanup between engines, median over 5 runs) to measure pure TTFT, decode-only TPS, and exact token parity across prompt lengths, prefill chunk sizes, and precisions.
- **Lesson:**
  - **Decode & End-to-End Advantage:** CUDA Graph decode capture and fused projections outperform eager/SDPA PyTorch HF across all tested lengths (**1.28x–1.52x** decode speedup, up to **134.30 TPS**) with bit-exact greedy token parity.
  - **Prefill Chunk Trade-off & Attention Bottleneck:** Single-pass prefill (`max_prefill_tokens >= prompt_len`) beats PyTorch SDPA TTFT at 32 tokens (**1.53x**) and 64 tokens (**1.17x**), while at 120 tokens (`15.26 ms` vs `12.67 ms`) standard two-pass GQA global-memory traffic shows where a future FlashAttention-style online-softmax fused kernel would yield the next prefill gain.
- **Reproduce:**
  ```bash
  python3 benchmarks/compare_pytorch.py --suite --repeats 5
  ```