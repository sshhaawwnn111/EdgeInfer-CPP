# EdgeInfer-CPP

**A correctness-first C++17/CUDA inference runtime for Qwen2.5, built from GPU operators to a working single-layer decoder.**

> **目前狀態（2026-12-01）：** 已完成 FP32 單 Token、單層 Qwen2.5-0.5B Decoder 的主要算子與組合，使用**真實 Layer 0 權重**對照**自訂 PyTorch FP32 Reference**，5 個連續位置全部通過；CTest **7/7 PASS**。**尚未完成** Hugging Face 原生 `forward()` 交叉驗證、24 層完整模型推論或文字生成。
>
> 
> **Status:** Experimental / educational systems project, **not** a production-ready LLM serving engine.

## Overview / 專案目標

EdgeInfer-CPP 的目標是由底層開始實作可理解、可驗證、可量測的 LLM 推論系統，而不只是呼叫既有框架 API。核心聚焦於：

- 使用 **C++17、CUDA、cuBLAS** 建立可重用的 GPU 運算元件。
- 實作 **RoPE、Grouped-Query Attention (GQA)、KV Cache、RMSNorm、SwiGLU** 與完整 Decoder Block。
- 使用 **CPU / PyTorch Reference** 驗證數值正確性，再逐步接上真實模型權重。
- 未來比較 **精度、延遲、吞吐量與記憶體使用量**，作為 FP16/BF16、量化、Kernel Fusion 和推論最佳化的基準。

### Current execution path / 已實作計算路徑

```text
Input hidden state [896] (one token)
           |
      RMSNorm (input)
           |
  +---------------------------+
  | Q / K / V cuBLAS Linear   |
  | + Q/K/V projection biases |
  | RoPE (Q, K)               |
  | Append K/V into KV Cache  |
  | Causal GQA decode         |
  | Output cuBLAS Linear      |
  +---------------------------+
           |
      Residual Add
           |
   RMSNorm (post-attn)
           |
  Gate Linear [896 -> 4864]    Up Linear [896 -> 4864]
                \             /
                  SiLU(gate) * up
                         |
           Down Linear [4864 -> 896]
                         |
                    Residual Add
                         |
               Output hidden [896]
```

目前執行流程為**逐 Token Decode**；先前標示為 Prefill 的測試亦是循序處理 Token，**不是批次 Prefill Kernel**。

## Model configuration / 目標模型

| 設定 | Qwen2.5-0.5B-Instruct |
|---|---:|
| Hidden size | 896 |
| Decoder layers (target model) | 24 |
| Query heads | 14 |
| KV heads | 2 |
| Head dimension | 64 |
| MLP intermediate size | 4,864 |
| RMSNorm epsilon | `1e-6` |
| RoPE theta | `1,000,000` |
| Current runtime data type | FP32 |
| Current GQA cache limit | **16 tokens** |

第 0 層已支援 Q/K/V Projection Bias；Output Projection 與 MLP Projection 不使用 Bias。上述「24 層」是模型目標架構，**不是目前已完成的執行能力**。

## Implemented components / 已完成元件

| Component | Implementation / design | Verification |
|---|---|---|
| `CudaBuffer` | Move-only RAII GPU memory management | Buffer move / copy tests PASS |
| `KVCache` | Preallocated, contiguous, FP32 single-layer K/V; append / reset | Prefill-like append, decode, capacity, reset PASS |
| RMSNorm | FP32 CUDA reduction | CPU/GPU max abs `2.38419e-07` (Transformer ops test) |
| RoPE | Qwen-style split-half rotation | 18/18 targeted Q/K cases PASS |
| GQA | Causal single-token attention with shared-memory reduction | Standalone and integration tests PASS |
| Linear | cuBLAS SGEMM, `Y = X Wᵀ`, row-major API | 3 shapes PASS |
| Elementwise ops | Q/K/V bias add, SiLU × Up, residual add | 4/4 operators PASS |
| Attention layer | Q/K/V Linear + Bias → RoPE → KV Cache → GQA → Output Linear | 5 positions + reset PASS |
| Decoder layer | Attention + two RMSNorms + MLP + residuals | 5 positions + reset/reuse PASS |
| Weight loader validation | Flat little-endian FP32 `.bin` + expected shape/byte count | 12 weights + 5 embeddings round-trip PASS |
| Real-weight Layer 0 | Qwen2.5-0.5B Layer 0 weights vs **custom PyTorch FP32** | 5/5 positions PASS |

**注意：** GPU 單層算子正確性測試、真實權重匯入與完整模型可運作是不同的里程碑；這份 README 僅把有實測輸出的項目列為已完成。

## Numerical validation / 真實權重數值驗證

從 `Qwen/Qwen2.5-0.5B-Instruct` 的 Safetensors 取出第 0 層 12 組權重，轉為 FP32 並讀入 GPU；使用五個真實 Token Embeddings，在 Position 0–4 依序進行 Decode。

**比較對象：自訂 FP32 PyTorch Layer 0 Reference（非 Hugging Face 原生 `forward()`）。**

| Position | Max absolute error | RMSE | Failed elements | Nonfinite | Result |
|---:|---:|---:|---:|---:|---|
| 0 | `9.536743e-07` | `1.580277e-07` | 0 | 0 | PASS |
| 1 | `1.952052e-06` | `5.802414e-07` | 0 | 0 | PASS |
| 2 | `3.665686e-06` | `7.650173e-07` | 0 | 0 | PASS |
| 3 | `1.287460e-05` | `1.414413e-06` | 0 | 0 | PASS |
| 4 | `7.152557e-06` | `7.012295e-07` | 0 | 0 | PASS |

- **最大觀察誤差：** `1.287460e-05`（Position 3）。
- **測試容許值：** 對每一元素使用 `abs_error <= 1e-3 + 1e-3 * abs(reference)`；上表的數值是**實測誤差**，不是容許值。
- **限制：** 只有五個連續位置與單層的 FP32 測試；不能外推到長 Context、全部 24 層或其他精度。
- **下一個驗證關卡：** 與 Hugging Face **原生 Qwen2DecoderLayer Forward** 的輸出交叉比對，排除兩份自訂實作共享相同模型理解錯誤的可能。

### Test suite / 回歸測試

截至 2026-12-01，使用者本機實測：

```text
OperatorIntegration           Passed
LinearCorrectness            Passed
AttentionLayerCorrectness    Passed
TransformerOpsCorrectness    Passed
DecoderLayerCorrectness      Passed
RealWeightsRoundTrip         Passed
QwenLayer0Comparison         Passed

100% tests passed, 0 tests failed out of 7
Total Test time (real) = 4.53 sec
```

**4.53 秒是整套測試的 wall time，並非模型推論延遲、TTFT、TPOT 或 tokens/sec。**

## RMSNorm microbenchmarks / 初期微基準

以下是先前的獨立 RMSNorm benchmark；**不代表完整 Decoder 或 LLM 的效能**。

| Shape (`rows × hidden`) | Threads | Repeated launches (µs) | CUDA Graph replay (µs) |
|---|---:|---:|---:|
| `4 × 1024` | 512 | 3.210 | 2.395–2.396 |
| `4 × 4096` | 512 | 5.166 | 4.374–4.375 |
| `256 × 1024` | 256 | 8.812 | 7.998–7.999 |
| `256 × 4096` | 256 | 22.303 | 15.314–18.334 |

CUDA Graph 路徑測得較低時間，不應被解讀為 **RMSNorm Kernel 本體**獲得同等幅度的加速。測試條件、GPU 時脈和重複次數都會影響結果。完整矩陣與歷程請見 [`DEVLOG.md`](DEVLOG.md)。

## Development environment / 開發環境

以下為已成功執行測試的**本機環境紀錄**，不是通用或官方保證的相容性組合。

| Item | Tested environment |
|---|---|
| OS | Ubuntu 26.04.1 LTS (dual boot) |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, ~6 GB VRAM |
| NVIDIA driver | 595.99.02 |
| Driver-reported CUDA capability | 13.2 |
| CUDA Toolkit / `nvcc` | 12.4.131 |
| C++ compiler | GCC / G++ 15.2.0 |
| CMake | 4.2.3 |
| C++ / CUDA standard | C++17 |
| CUDA architecture target | `sm_89` (RTX 4050 Ada) |

`nvidia-smi` 的 CUDA Version 是驅動支援的版本資訊，**不等於**安裝的 `nvcc` Toolkit 版本。上述組合在本機可成功編譯、執行；不宣稱所有組合都在 NVIDIA 官方支援矩陣內。

## Repository structure / 專案結構

下列為開發過程中已建立或使用的主要路徑（非完整 `tree` 輸出）：

```text
EdgeInfer-CPP/
├── CMakeLists.txt
├── include/edgeinfer/
│   ├── cuda_buffer.h
│   ├── cuda_check.h
│   ├── kv_cache.h
│   ├── linear.h
│   ├── rope.h
│   ├── attention.h
│   ├── attention_layer.h
│   ├── transformer_ops.h
│   └── decoder_layer.h
├── src/kernels/
│   ├── rope.cu
│   ├── gqa_attention.cu
│   ├── linear.cu
│   └── transformer_ops.cu
├── tests/
│   ├── operator_integration_test.cu
│   ├── linear_test.cu
│   ├── attention_layer_test.cu
│   ├── transformer_ops_test.cu
│   ├── decoder_layer_test.cu
│   ├── real_weights_test.cu
│   └── qwen_layer0_compare_test.cu
├── scripts/
│   ├── export_layer0.py
│   ├── generate_layer0_reference.py
│   └── verify_hf_layer0.py     # prepared, native HF validation not yet reported
├── benchmarks/               # earlier RMSNorm benchmarks
├── models/                   # downloaded models; not committed
├── data/
│   └── qwen2.5-0.5b/
│       ├── layer0/            # exported tensors and references; not committed
│       └── layer1/            # exported tensors and references; not committed
├── DEVLOG.md
└── README.md
```

部分較早的實驗檔案可能位於其他路徑；如要發布精確檔案清單，請以目前實際的 `tree` / Git Repository 為準。

## Build & test / 建置與測試

### Requirements

- Linux、可用的 NVIDIA GPU 與 CUDA Toolkit。
- CMake、C++17 相容編譯器、cuBLAS。
- 若要重現真實模型權重驗證：Python 3、PyTorch、NumPy、`safetensors`、`huggingface_hub`。
- **注意：** CMake 目前設定 `CMAKE_CUDA_ARCHITECTURES=89`，使用其他 GPU 需調整架構。請依當地 CUDA Toolkit 對 Host Compiler 的相容性調整工具鏈。

### Compile

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

### Run synthetic correctness tests

```bash
./build/operator_integration_test
./build/linear_test
./build/attention_layer_test
./build/transformer_ops_test
./build/decoder_layer_test
```

### Reproduce real Layer 0 validation

1. 建立或啟用 Python 虛擬環境，安裝依賴。
2. 從 Hugging Face 下載 `Qwen/Qwen2.5-0.5B-Instruct` 的 `config.json`、`model.safetensors` 至 `models/qwen2.5-0.5b/`（應遵守模型授權與使用條款）。
3. 匯出權重與 Reference。

```bash
python -m pip install torch numpy safetensors huggingface_hub
python scripts/export_layer0.py
python scripts/generate_layer0_reference.py

./build/real_weights_test data/qwen2.5-0.5b/layer0
./build/qwen_layer0_compare_test data/qwen2.5-0.5b/layer0
ctest --test-dir build --output-on-failure
```

**重要：** CTest 中的真實權重測試依賴 `data/qwen2.5-0.5b/layer0/` 存在；如果尚未下載／匯出模型資料，這些測試不會像一般純程式測試一樣開箱即過。這些 `.bin` 為本地測試產物，不包含在 Repository。

### Native Hugging Face cross-check (pending)

已規劃使用 `scripts/verify_hf_layer0.py`，以 Hugging Face 原生 Forward 擷取 Layer 0 輸出，再與自訂 PyTorch / EdgeInfer 輸出比對。**截至本 README 日期尚未收到此項測試的執行結果，因此不能宣稱已通過。**

## Design choices & limitations / 工程取捨與限制

- **Correctness before performance：** 先使用 FP32、CPU/PyTorch Reference 與 CTest 穩定數值行為，再追求低精度與融合最佳化。
- **Row-major cuBLAS mapping：** 透過 SGEMM 的轉置旗標與維度安排，避免為 `Y = XWᵀ` 額外建立矩陣轉置 Buffer；**這不代表整體推論零拷貝**。
- **Persistent GPU buffers：** `CudaBuffer` 與單層 KV Cache 重用裝置記憶體；仍有同步、複製與 cuBLAS 開銷。
- **Single-token decode only：** 尚未實作真正的 Batch Prefill、Continuous Batching 或 Paged Attention。
- **Limited context：** 目前 GQA Kernel 最多支援 **16 tokens**，無法處理一般長 Prompt。
- **Model scope：** 只驗證了真實 Qwen **Layer 0**；目前沒有完整 24 層推論、Tokenizer、Logits 或 Autoregressive Generation。
- **No measured end-to-end speedup：** 尚無正式的 TTFT、TPOT、tokens/sec、Peak VRAM、PyTorch/vLLM 公平對照，不應寫出「提升 X%」之類結論。

## Roadmap / 接下來的里程碑

- [x] CUDA Kernel 與 CPU/GPU Numerical Tests
- [x] FP32 RoPE、GQA、KV Cache、Linear、RMSNorm、SwiGLU
- [x] 模組化 Runtime、Attention Layer 與 Decoder Layer
- [x] 匯出／載入真實 Qwen2.5 Layer 0 權重
- [x] 真實 Layer 0 與自訂 PyTorch Reference 比對（5/5 PASS）
- [ ] **與 Hugging Face 原生 Layer 0 Forward 交叉驗證**
- [ ] 將現有 16-token GQA 擴展至實際可用 Context
- [ ] 支援真正的 Batched Prefill、合理的 Stream/Workspace 管理
- [ ] 串接 24 層 Decoder、Final RMSNorm、LM Head
- [ ] Tokenizer 與 Autoregressive Token Generation
- [ ] 測量 End-to-end Latency、Throughput、Peak VRAM
- [ ] FP16 / BF16、INT8 / INT4、Kernel Fusion 與可重現的效能比較

## Development notes / 開發紀錄

逐階段的實測數據、架構決策與踩坑紀錄詳見 **[`DEVLOG.md`](DEVLOG.md)**。其中記載較完整的 RMSNorm Benchmark 表、所有已確認的 Milestone，以及下一步尚未驗證的項目。

## Acknowledgments & references

- [Qwen2.5-0.5B-Instruct — Hugging Face model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [NVIDIA CUDA Documentation](https://docs.nvidia.com/cuda/)
- [NVIDIA cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)

---

*Last updated: 2026-12-01. All measured results are tied to the stated test setup; unverified claims are intentionally excluded.*
