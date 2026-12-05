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

### M08 — Attention Layer and Transformer operators (2026-11-30)

- **Core evidence:** Attention Layer positions 0–4 and reset **PASS**, initial max abs up to **1.71363e-07**. RMSNorm **2.38419e-07**, Bias Add **0**, SiLU×Up **1.19209e-07**, Residual Add **0**: all PASS. With Q/K/V bias added, positions 0–4 and reset again PASS, max abs **1.63913e-07**.
- **Architecture decision:** Compose `Q/K/V Linear → RoPE → KV Cache → GQA → O Linear`; add separate RMSNorm, bias, SiLU×Up and residual kernels, including Q/K/V projection biases used by Qwen2.5.
- **Lesson:** Qwen Q/K/V projections require bias, while output projection and MLP projections do not in the targeted architecture. An attention module that passes synthetic-weight tests without these biases is not yet model-compatible.

### M09 — Full single-layer Decoder Block (2026-11-30)

- **Core evidence:** Decoder positions 0–4 **5/5 PASS**, reset-and-reuse **PASS**; max abs **2.98023e-08** for each reported step.
- **Architecture decision:** Compose pre-attention RMSNorm, Attention, residual, post-attention RMSNorm, Gate/Up Linears, SiLU×Up, Down Linear and final residual; reuse preallocated device activation buffers.
- **Lesson:** Very small errors with synthetic low-magnitude weights can be dominated by residual paths; they do **not** replace real-weight and intermediate-tensor validation.

### M10 — Real Qwen2.5-0.5B Layer 0 weight export and loading (2026-12-01)

- **Core evidence:** **12/12 weight files** match expected shapes; **17/17** GPU round-trip file tests PASS (12 weights + 5 token embeddings). Total exported FP32 Layer 0 weight storage: **59,649,536 bytes = 56.8862 MiB**.
- **Architecture decision:** Export Layer 0 Safetensors tensors into simple little-endian FP32 row-major `.bin` files plus a shape manifest; validate exact file sizes and byte-for-byte H2D/D2H round-trips.
- **Lesson:** Separate weight serialization/integrity from numerical model correctness. This validates data movement, **not** inference output.

### M11 — Real-weight Decoder Layer 0 vs custom PyTorch reference (2026-12-01)

| Position | Max abs error | RMSE | Failures | Nonfinite | Result |
|---:|---:|---:|---:|---:|---|
| 0 | 9.536743e-07 | 1.580277e-07 | 0 | 0 | PASS |
| 1 | 1.952052e-06 | 5.802414e-07 | 0 | 0 | PASS |
| 2 | 3.665686e-06 | 7.650173e-07 | 0 | 0 | PASS |
| 3 | 1.287460e-05 | 1.414413e-06 | 0 | 0 | PASS |
| 4 | 7.152557e-06 | 7.012295e-07 | 0 | 0 | PASS |

- **Core evidence:** Real Qwen Layer 0 vs **custom FP32 PyTorch reference:** **5/5 PASS**, largest max abs **1.287460e-05**, all failures/nonfinite **0**. Complete CTest at this checkpoint: **7/7 PASS**, 0 failed, total elapsed **4.53 s** (**test suite wall time, not inference latency**).
- **Architecture decision:** Validate real Qwen Layer 0 weights and actual token embeddings with independent PyTorch FP32 math before attempting all 24 layers; report max abs, RMSE, worst index, failure count and nonfinite count.
- **Lesson:** A custom PyTorch reference can share the same conceptual mistake as custom C++/CUDA. **Native Hugging Face `forward()` cross-validation is planned, not yet evidenced as PASS.**

### M12 — Real-weight Decoder 2 Layer stack vs official HF inference reference (2026-12-02)
- **Core evidence:**
- **Architecture decision:**
- **Lesson:** 

### M13 — General Decoder Layers (2026-12-02)
- **Core evidence:**Build general decode layer stack, from 1 to 24 layers.
- **Architecture decision:**Use alternating buffers to store layer's intermediate result to save space.
- **Lesson:** 
    - Context Limit： 現有 GQA 仍只支援最多 16 Tokens。
    - 記憶體： 各層權重一次駐留 GPU，尚未進行顯存使用量與 Peak Memory Profiling。
    - 錯誤恢復： 如果 Forward 中途 CUDA 執行失敗，部分層的 KV Cache 可能已增加長度；目前不能直接安全重試，應先 Reset。
    - Stream 管理： 仍使用預設 Stream，且每層 Forward 都有同步開銷。
    - 測試強度： 目前主要驗證五個位置與 Reset，仍須加入更長序列、邊界值及不同輸入資料的測試。

### M14 — Testing against official hugging face model inference (2026-12-03)
- **Core evidence:** 2 decode layer first. 
- **Architecture decision:** generate reference data with python script using hugging face model.
- **Lesson:** 

### M15 — Refactor Code Base (2026-12-04)
- **Core evidence:** Refactor the code-base, decoupling header files, seperating responsibilities.
- **Architecture decision:** 
```text
EdgeInfer-CPP/
├── CMakeLists.txt
├── include/edgeinfer/
│   ├── core/
│   ├── io/
│   ├── kernels/
│   ├── model/
│   └── runtime/
├── src/
│   ├── io/
│   ├── kernels/
│   ├── model/
│   └── runtime/
├── apps/
├── tests/
├── scripts/
├── experiments/
├── benchmarks/
├── data/       # local exported tensors and references
├── models/     # downloaded model files
├── DEVLOG.md
└── README.md
```
- **Lesson:** 

### M16 — Small optimization (2026-12-04)
- **Core evidence:** 
    - Update max token length to 128

    - Optimize by making input embedding and output LM head use the same weight in GPU memory.

- **Architecture decision:** 
- **Lesson:** 

### M17 — Long prompt test and Initial Benchmark (2026-12-05)
- **Core evidence:** 
    - Prompt length : 32, 64, 120 + 8 auto-regressive token generation test passed.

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
    - Moved application, benchmark, and test target definitions into their respective subdirectories’ CMakeLists.txt files, keeping the root CMakeLists.txt focused on shared configuration.
- **Lesson:** 
  - Current prompt prefill is sequential, so total request latency increases with prompt length.
  - Decode-only TPS measures the 7 tokens generated after prefill. The first generated token is produced during prefill, so this metric excludes it. End-to-end TPS counts all 8 generated tokens and includes both prefill and decode; it is useful for full-request throughput, but is not decode-only TPS.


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

