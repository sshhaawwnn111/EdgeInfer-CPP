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

    // input/output: device [tokens, H]. Decode requires tokens == 1;
    // prefill automatically processes tokens in configured-size chunks.
    // input and output must not alias.
    template <typename T>
    void forward(
        const T* input,
        T* output,
        int tokens,
        bool decode);

    template <typename T>
    void forward_decode_graph(
        const T* input,
        T* output);

    void reset();

    std::size_t num_layers() const;

    int cache_length() const;

    int max_context() const;

    ModelWeightPrecision precision() const;

    bool cache_lengths_equal(int length) const;

private:
    class LayerState;

    template <typename T>
    void run(
        const T* input,
        T* output,
        int tokens,
        bool decode);

    template <typename T>
    void capture_decode_graph();

    // CublasHandle must outlive all DecoderLayers.
    CublasHandle handle_;

    std::vector<std::unique_ptr<LayerState>> layers_;

    int max_tokens_ = 16;
    int max_prefill_tokens_ = 16;
    ModelWeightPrecision precision_ = ModelWeightPrecision::FP32;

    CudaBuffer buffer_a_;
    CudaBuffer buffer_b_;
    CudaBuffer graph_input_;
    CudaBuffer graph_output_;
    CudaBuffer decode_state_;
    int* decode_state_host_ = nullptr;
    cudaStream_t decode_stream_ = nullptr;
    cudaEvent_t decode_complete_ = nullptr;
    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;
};

extern template void TransformerModel::forward_decode_graph<float>(
    const float* input,
    float* output);

extern template void TransformerModel::forward_decode_graph<__half>(
    const __half* input,
    __half* output);

extern template void TransformerModel::forward<float>(
    const float* input,
    float* output,
    int tokens,
    bool decode);

extern template void TransformerModel::forward<__half>(
    const __half* input,
    __half* output,
    int tokens,
    bool decode);

} // namespace edgeinfer
