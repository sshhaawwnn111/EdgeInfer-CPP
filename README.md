# EdgeInfer-CPP

**A correctness-first C++17/CUDA inference runtime for Qwen2.5, validated end-to-end against Hugging Face in FP32.**

> **目前狀態（2026-12-13）：** 已完成 Qwen2.5-0.5B-Instruct 的 24 層 FP32 前向驗證。Runtime 直接讀取單一 Hugging Face Safetensors 檔案，自動將 BF16/F16/F32 權重轉為 FP16 或 FP32，並在載入時融合 QKV 與 Gate-Up 權重；舊 `.bin` 權重匯出路徑已移除。FP16 尚未完成數值 parity 或正式效能比較。
>
> 
> **Status:** Experimental / educational systems project, **not** a production-ready LLM serving engine.

## Overview / 專案目標

EdgeInfer-CPP 的目標是由底層開始實作可理解、可驗證、可量測的 LLM 推論系統，而不只是呼叫既有框架 API。核心聚焦於：

- 使用 **C++17、CUDA、cuBLAS** 建立可重用的 GPU 運算元件。
- 實作 **RoPE、Grouped-Query Attention (GQA)、KV Cache、RMSNorm、SwiGLU** 與完整 Decoder Block。
- 使用 **CPU / PyTorch Reference** 驗證數值正確性，再逐步接上真實模型權重。
- 未來比較 **精度、延遲、吞吐量與記憶體使用量**，作為 FP16/BF16、量化、Kernel Fusion 和推論最佳化的基準。

### Decoder block execution path / Decoder Block 計算路徑

```text
Input hidden state [896] (one token, sequential decode)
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

Runtime 對 prompt embeddings 依設定的 chunk size 批次執行 24 個 Decoder Blocks，並對最後一個 prompt token 計算 logits；後續生成仍為**逐 Token Decode**。目前不支援多 request continuous batching。

## Model configuration / 目標模型

| 設定 | Qwen2.5-0.5B-Instruct |
|---|---:|
| Hidden size | 896 |
| Decoder layers | 24 |
| Query heads | 14 |
| KV heads | 2 |
| Head dimension | 64 |
| MLP intermediate size | 4,864 |
| RMSNorm epsilon | `1e-6` |
| RoPE theta | `1,000,000` |
| Runtime compute / weight types | FP32, FP16 |
| Current context limit | **128 tokens** |
| Default prompt prefill chunk | **16 tokens** |

第 0 層已支援 Q/K/V Projection Bias；Output Projection 與 MLP Projection 不使用 Bias。24 層均已接入 FP32 前向執行路徑。

## Implemented components / 已完成元件

| Component | Implementation / design | Verification |
|---|---|---|
| `CudaBuffer` | Move-only RAII GPU memory management | Buffer move / copy tests PASS |
| `KVCache` | Preallocated, contiguous, FP32 single-layer K/V; append / reset | Prefill-like append, decode, capacity, reset PASS |
| RMSNorm | FP32 CUDA reduction, single-token and batched rows | Single-token test PASS; batched prefill regression pending |
| RoPE | Qwen-style split-half rotation | 18/18 targeted Q/K cases PASS |
| GQA | Causal single-token decode and multi-token prefill | Decode tests PASS; batched prefill regression pending |
| Linear | cuBLAS SGEMM, `Y = X Wᵀ`, row-major API | 3 shapes PASS |
| Elementwise ops | Q/K/V bias add, SiLU × Up, residual add | 4/4 operators PASS |
| Attention layer | Q/K/V Linear + broadcast Bias + batched RoPE/GQA + KV Cache | Decode tests PASS; chunked prefill regression pending |
| Decoder layer | Attention + batched RMSNorm/MLP/residual path | Single-token test PASS; batched prefill regression pending |
| Native Safetensors loader | C++ header parsing; BF16/F16/F32 storage to FP16/FP32 compute weights; QKV/Gate-Up fusion during load | Fixture tests PASS; local BF16 Qwen model generated using FP16 and FP32 |
| Real-weight Layer 0 | Qwen2.5-0.5B Layer 0 weights vs **custom PyTorch FP32** | 5/5 positions PASS |
| Full Qwen2.5-0.5B forward | 24 Decoder layers + per-layer KV Cache + Final RMSNorm + tied embedding / LM Head | 5 token positions vs Hugging Face FP32; argmax matched, strict mixed tolerance PASS |

**注意：** 單層自訂 Reference 驗證與完整模型 Hugging Face 交叉驗證是不同的測試；以上只列出已實際執行並通過的項目。

## Numerical validation / 數值驗證

### Full-model Hugging Face FP32 cross-check

完整 Qwen2.5-0.5B-Instruct FP32 前向推論與 Hugging Face FP32 結果比對，涵蓋 24 層 Decoder、Final RMSNorm 與完整詞彙 logits（151,936 維）。在 5 個測試 Token 位置，全部位置的 Greedy Argmax Token ID 與 Hugging Face 一致，所有 logits 均通過嚴格混合絕對／相對誤差檢查。

- 測試位置：**5/5 PASS**，Greedy Argmax Token ID **5/5 一致**。
- 全域最大 logits 絕對誤差：`9.536743e-05`。
- 各位置 RMSE：`1.138070e-05` 至 `1.855153e-05`。
- Strict mixed absolute/relative tolerance：**0 failures**。
- KV Cache reset 測試：**PASS**。

### Real-weight Layer 0 comparison / 真實權重單層比對

使用 Qwen2.5-0.5B-Instruct 的 Layer 0 真實權重，將 EdgeInfer 輸出與自訂 FP32 PyTorch Layer 0 Reference 比對；此為較早的單層測試，與上方完整模型 Hugging Face 驗證分開記錄。

| Position | Max absolute error | RMSE | Failed elements | Nonfinite | Result |
|---:|---:|---:|---:|---:|---|
| 0 | `9.536743e-07` | `1.580277e-07` | 0 | 0 | PASS |
| 1 | `1.952052e-06` | `5.802414e-07` | 0 | 0 | PASS |
| 2 | `3.665686e-06` | `7.650173e-07` | 0 | 0 | PASS |
| 3 | `1.287460e-05` | `1.414413e-06` | 0 | 0 | PASS |
| 4 | `7.152557e-06` | `7.012295e-07` | 0 | 0 | PASS |

單層測試容許值為每一元素 `abs_error <= 1e-3 + 1e-3 * abs(reference)`；表中為實測誤差。

### Test suite / 回歸測試

截至 2026-12-13，原生 Safetensors 載入整合後的本機 CTest：

```text
OperatorIntegration           Passed
KVCacheRuntime                Passed
LinearCorrectness            Passed
AttentionLayerCorrectness    Passed
CausalGQACorrectness         Passed
TransformerOpsCorrectness    Passed
DecoderLayerCorrectness      Passed
SafetensorsLoader             Passed
QwenGreedyGeneration          Passed

100% tests passed, 0 tests failed out of 9
Total Test time (real) = 11.12 sec
```

**11.12 秒是整套測試的 wall time，並非模型推論延遲、TTFT、TPOT 或 tokens/sec。** `QwenGreedyGeneration` 需先下載模型並產生參考資料。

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

以下列出目前專案的主要程式碼與工具目錄；本機模型權重、匯出資料及建置產物不完整列出。

```text
EdgeInfer-CPP/
├── CMakeLists.txt
├── include/edgeinfer/
│   ├── core/       # CUDA memory and error utilities
│   ├── io/         # Tensor loading
│   ├── kernels/    # GPU operator interfaces
│   ├── model/      # Attention and Transformer layers
│   └── runtime/    # KV cache, weights, inference engine
├── include/third_party/ # Vendored nlohmann/json single header and license
├── src/
│   ├── io/
│   ├── kernels/
│   ├── model/
│   └── runtime/
├── apps/
│   └── edgeinfer_generate.cpp
├── tests/          # Correctness and regression tests
├── scripts/        # Hugging Face reference generation
├── experiments/    # Standalone kernel experiments
├── benchmarks/
├── data/           # Local generation references; not committed
├── models/         # Downloaded model files; not committed
├── DEVLOG.md
└── README.md
```

`build/` 與 Python 虛擬環境是本機產物，不列入專案程式碼結構。

## Build & test / 建置與測試

### Requirements

- Linux、可用的 NVIDIA GPU 與 CUDA Toolkit。
- CMake、C++17 相容編譯器、cuBLAS。
- 原生 Safetensors 推論不需要 Python 權重轉換依賴。若要產生 Hugging Face 生成參考 token，才需要 Python 3、PyTorch、Transformers 與 tokenizer 依賴。
- Python 擴充模組另外需要 Python development headers、pybind11、Transformers 與 protobuf。
- **注意：** CMake 目前設定 `CMAKE_CUDA_ARCHITECTURES=89`，使用其他 GPU 需調整架構。請依當地 CUDA Toolkit 對 Host Compiler 的相容性調整工具鏈。

### Compile

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

### Build & Run Python Extension (End-to-End Text Generation)

確保系統已安裝 Python 開發標頭檔（Ubuntu 需有 `python3-dev`），並在已啟動虛擬環境（`.venv`）的狀態下安裝依賴與編譯擴充模組：

```bash
# 1. 安裝 Python 端依賴（含 pybind11 與 Hugging Face Tokenizer）
python3 -m pip install pybind11 transformers protobuf

# 2. 編譯 C++ 核心引擎與 pybind11 Python 模組（預設已啟用 EDGEINFER_BUILD_PYTHON=ON）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

編譯完成後，共享模組（edgeinfer*.so）會輸出至 build/python/。模型資料夾必須包含 `model.safetensors`；範例會使用同資料夾內的 tokenizer 檔案，若未下載則從 Hugging Face 取得 Qwen2.5 tokenizer。也可用 `--tokenizer` 指定本機 tokenizer 目錄或 Hub model ID。

```Bash
PYTHONPATH=build/python python3 examples/chat_demo.py \
  --model models/qwen2.5-0.5b \
  --prompt "用一句話介紹你自己" \
  --max-new-tokens 32
```

執行架構與目前限制：

職責分離： Python 端僅負責透過 Hugging Face AutoTokenizer 進行文字與 Token IDs 的編解碼；底層矩陣運算、KV Cache 與 CUDA Graph 推論全數由 C++/CUDA InferenceEngine.generate() 執行（推論期間自動釋放 Python GIL）。

目前執行邊界： 模型支援直接讀取官方 model.safetensors（自動偵測 BF16/FP16/FP32 並轉型為目標推論精度）；一般 `generate()` 固定生成指定數量，串流 `generate_stream()` 可由 callback 停止（範例在 EOS 停止）；最大 Context 長度上限為 128 tokens。

Python 端使用 Hugging Face `AutoTokenizer` 將文字轉成 token IDs；`InferenceEngine.generate()` 接收整數清單並回傳新生成的 token IDs，`generate_stream()` 則逐 token 呼叫 callback，callback 回傳 `False` 可提早停止。範例以累積解碼方式串流輸出，Context 上限為 128 tokens。

### Run synthetic correctness tests

```bash
./build/operator_integration_test
./build/linear_test
./build/attention_layer_test
./build/transformer_ops_test
./build/decoder_layer_test
```

### Run directly from Safetensors

將官方 `config.json` 與單一 `model.safetensors` 放至模型目錄後，可直接載入，不需先執行 Python 權重轉換。`--precision` 可指定 FP16 或 FP32；CLI 預設仍為 FP32。

```bash
./build/apps/edgeinfer_generate \
  --model-root models/qwen2.5-0.5b \
  --precision fp16 \
  --prompt-ids 40 \
  --max-new-tokens 1
```

目前模型架構尺寸仍固定為 Qwen2.5-0.5B；多檔分片 Safetensors 尚未支援。

### Run the correctness suite

下載 `Qwen/Qwen2.5-0.5B-Instruct` 的 `config.json` 與單一 `model.safetensors` 至 `models/qwen2.5-0.5b/`，並準備生成參考資料：

```bash
python -m pip install torch transformers
python scripts/generate_greedy_reference.py
ctest --test-dir build --output-on-failure
```

CTest 中的 `QwenGreedyGeneration` 需要本機模型與 `data/qwen2.5-0.5b/greedy_reference/` 參考資料；核心算子與 Safetensors fixture 測試不需下載模型。

## Design choices & limitations / 工程取捨與限制

- **Correctness before performance：** 先使用 FP32、CPU/PyTorch Reference 與 CTest 穩定數值行為，再追求低精度與融合最佳化。
- **Row-major cuBLAS mapping：** 透過 SGEMM 的轉置旗標與維度安排，避免為 `Y = XWᵀ` 額外建立矩陣轉置 Buffer；**這不代表整體推論零拷貝**。
- **Persistent GPU buffers：** `CudaBuffer` 與 per-layer KV Cache 重用裝置記憶體；仍有同步、複製與 cuBLAS 開銷。
- **Chunked prompt prefill：** Prompt 會以可設定的 chunk size 批次處理；預設每段 16 tokens。生成階段仍逐 token decode，尚無 Continuous Batching 或 Paged Attention。
- **Limited context：** 目前每個序列最多支援 **128 tokens**，無法處理一般長 Prompt。
- **Generation scope：** 核心提供 token-ID greedy generation 與 callback 串流停止；可選 pybind11 模組與範例串接 Hugging Face Tokenizer。
- **Precision scope：** 完整模型數值 parity 已驗證 FP32；FP16 已支援並完成本機 BF16 權重生成 smoke test，但尚未完成 FP16 parity、BF16 計算路徑或 INT4 最佳化。
- **No measured end-to-end speedup：** 尚無正式的 TTFT、TPOT、tokens/sec、Peak VRAM、PyTorch/vLLM 公平對照，不應寫出「提升 X%」之類結論。

## Roadmap / 接下來的里程碑

- [x] CUDA Kernel 與 CPU/GPU Numerical Tests
- [x] FP32 RoPE、GQA、KV Cache、Linear、RMSNorm、SwiGLU
- [x] 模組化 Runtime、Attention Layer 與 Decoder Layer
- [x] 原生載入官方 Qwen2.5 Safetensors 權重
- [x] **完整 24 層 FP32 前向與 Hugging Face 比對（5 個 Token 位置）**
- [x] C++ 原生 Safetensors 載入（BF16/F16/F32 自動轉 FP16/FP32，載入時融合 QKV / Gate-Up）
- [ ] 將現有 16-token GQA 擴展至實際可用 Context
- [ ] 驗證 chunked Batched Prefill，並量測 Stream/Workspace 與效能
- [x] 串接 24 層 Decoder、Final RMSNorm、Tied Embedding / LM Head
- [x] 可選 pybind11 Python 模組與 Hugging Face Tokenizer 聊天範例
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

*Last updated: 2026-12-03. All measured results are tied to the stated test setup; unverified claims are intentionally excluded.*
