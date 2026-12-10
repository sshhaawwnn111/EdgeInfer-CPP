#pragma once

#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/runtime/model_weights.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

namespace edgeinfer {

class TransformerModel {
public:
    static constexpr int H = 896;
    static constexpr int K = 128;
    static constexpr int M = 4864;

    // One directory per decoder layer, in execution order.
    // Example: { "data/qwen2.5-0.5b/layer0",
    //            "data/qwen2.5-0.5b/layer1" }
    explicit TransformerModel(
        const std::vector<std::filesystem::path>& directories,
        int max_tokens = 16);

    // max_tokens is the KV context capacity; max_prefill_tokens is the
    // per-call prefill limit and temporary activation capacity.
    TransformerModel(
        const std::vector<std::filesystem::path>& directories,
        int max_tokens,
        int max_prefill_tokens);

    TransformerModel(
        const std::vector<std::filesystem::path>& directories,
        int max_tokens,
        int max_prefill_tokens,
        ModelWeightPrecision precision);

    ~TransformerModel();

    TransformerModel(const TransformerModel&) = delete;
    TransformerModel& operator=(const TransformerModel&) = delete;

    // Device FP32 pointers, each with at least H elements.
    // input and output must not alias.
    // Sequential single-token execution, default CUDA stream.
    void forward(const float* input, float* output);

    // Device FP16 pointers, each with at least H elements.
    void forward(const __half* input, __half* output);

    // input/output: device FP32 [tokens, H].
    // Automatically processes the prompt in configured-size chunks.
    // input and output must not alias.
    void prefill(
        const float* input,
        float* output,
        int tokens);

    // input/output: device FP16 [tokens, H].
    void prefill(
        const __half* input,
        __half* output,
        int tokens);

    void reset();

    std::size_t num_layers() const;

    int cache_length() const;

    int max_context() const;

    ModelWeightPrecision precision() const;

    bool cache_lengths_equal(int length) const;

private:
    class LayerState;

    // CublasHandle must outlive all DecoderLayers.
    CublasHandle handle_;

    std::vector<std::unique_ptr<LayerState>> layers_;

    int max_tokens_ = 16;
    int max_prefill_tokens_ = 16;
    ModelWeightPrecision precision_ = ModelWeightPrecision::FP32;

    CudaBuffer buffer_a_;
    CudaBuffer buffer_b_;
};

} // namespace edgeinfer
