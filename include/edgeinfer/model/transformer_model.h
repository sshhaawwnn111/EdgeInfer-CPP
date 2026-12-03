#pragma once

#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/kernels/linear.h"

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

    ~TransformerModel();

    TransformerModel(const TransformerModel&) = delete;
    TransformerModel& operator=(const TransformerModel&) = delete;

    // Device FP32 pointers, each with at least H elements.
    // input and output must not alias.
    // Sequential single-token execution, default CUDA stream.
    void forward(const float* input, float* output);

    void reset();

    std::size_t num_layers() const;

    int cache_length() const;

    int max_context() const;

    bool cache_lengths_equal(int length) const;

private:
    class LayerState;

    // CublasHandle must outlive all DecoderLayers.
    CublasHandle handle_;

    std::vector<std::unique_ptr<LayerState>> layers_;

    CudaBuffer buffer_a_;
    CudaBuffer buffer_b_;

    // Current implementation's GQA context limit.
    int max_tokens_ = 16;
};

} // namespace edgeinfer
