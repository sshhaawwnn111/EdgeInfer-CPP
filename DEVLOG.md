# EdgeInfer-CPP — Development Log

> **Project:** Lightweight C++17 / CUDA LLM Inference Runtime  
> **Primary goal:** AI infrastructure / LLM inference systems; preserve a path toward GPU kernel and compiler optimization.  
> **Last updated:** 2026-12-01  
> **Evidence policy:** Results below are taken from terminal output shared during development. `PASS` applies **only to the tested configurations**. A proposed implementation or planned test is **not** marked complete.

## Environment and methodology

- **System:** Ubuntu 26.04.1 LTS (dual boot)
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU, approximately 6 GB VRAM (reported 6141 MiB)
- **NVIDIA driver:** 595.99.02 (`nvidia-smi`), reported CUDA driver capability 13.2
- **CUDA compiler:** `nvcc` 12.4.131; **C++ compiler:** GCC/G++ 15.2.0; **CMake:** 4.2.3
- **Build validation:** A CUDA vector-add executable successfully ran with `PASS`. This does not independently establish that *all* CUDA 12.4 / GCC 15.2 combinations are officially supported.
- **Numerical validation:** CPU references, then an independently implemented FP32 PyTorch reference for real Qwen Layer 0. Official Hugging Face native-forward cross-check is **not yet confirmed**.
- **Benchmark scope:** RMSNorm kernel measurements only. No end-to-end TTFT, TPOT, tokens/sec or peak inference VRAM results yet.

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

### M14 — Optimize: Remove LM head pass for sequential prefill (2026-12-05)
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
  - Ran `./build/benchmarks/benchmark_generate` with prompt lengths 32, 64, and 120, 8 generated tokens, and 5 repeats per length. All **15/15 trials passed correctness**.


- **Architecture decision:**
  - During sequential prefill, run the final RMSNorm and LM Head only for the last prompt token; skip both and the CPU argmax for earlier prompt tokens. Continue computing logits for every generated token.

- **Lesson:**
  - Compared with M12, median prefill + first-token latency fell by **26.2%** (32 tokens), **27.5%** (64), and **27.6%** (120), while mean decode latency stayed similar. Avoiding 31 unnecessary LM Head projections per request directly improves prefill and end-to-end latency without changing generated-token decoding.


### M14 — Skip Redundant Prefill LM Head & Isolate Inference Profiling (2026-12-05 to 12-07)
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


## Next experiment / entry template

### M12 — Official Hugging Face native Layer 0 cross-check (PENDING)

- **Goal:** Feed the same five FP32 embeddings into the *native Hugging Face model forward*, capture Layer 0 output before final model RMSNorm, and compare to both custom PyTorch and EdgeInfer-CPP.
- **Data to record:** `max_abs`, `RMSE`, `failures/nonfinite`, Transformers/PyTorch versions, precision, attention backend and commit SHA.
- **Decision / pitfall:** Record the actual cause of any mismatch; do not label official parity as complete until the test runs and passes.

### Copy/paste mini-template for later milestones

```md
### Mxx — <milestone> (YYYY-MM-DD)
- **3 key numbers:** <correctness>, <latency/throughput or memory>, <test pass count>
- **Architecture decision:** <one sentence on the chosen design and reason>
- **Pitfall / lesson:** <one sentence explaining a real limitation or fix>
- **Reproduce:** `<command>`; GPU / CUDA / library versions / commit: `<values>`
```

## Resume / README evidence guardrails

- Safe claim now: *“Built a modular C++17/CUDA FP32 Qwen2.5-style single-layer decoder with cuBLAS, RoPE, GQA and a preallocated KV cache; validated real Layer 0 weights against a custom PyTorch FP32 reference across five token positions (max abs error ≤ 1.29e-5; seven CTest cases passed).”*
- **Do not claim yet:** Official Hugging Face native-forward parity; full LLM inference; INT4 support; fused-kernel acceleration; an X%/X× end-to-end speedup; benchmark latency derived from the 4.53-second CTest wall time.
- “Zero-copy transpose” refers to a **storage-interpretation trick for SGEMM**, not zero memory movement across the whole inference engine.

---
*This log records observed evidence separately from proposed next steps so future README and résumé claims remain reproducible.*

主要程式與工具目錄（略去個別測試、腳本和本機產物）：

