
#pragma once

#include "edgeinfer/model/attention_layer.h"
#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/kernels/linear.h"

namespace edgeinfer {

template <typename T>
struct DecoderWeightsT {
    const T* input_norm;
    const T* post_norm;
    const T* wqkv;
    const T* bqkv;
    const T* wo;
    const T* w_gate_up;
    const T* w_down;
};

using DecoderWeights = DecoderWeightsT<float>;
using DecoderWeightsFP16 = DecoderWeightsT<__half>;

class DecoderLayer {
public:
    static constexpr int H = 896;
    static constexpr int M = 4864;

    DecoderLayer(
        cublasHandle_t handle,
        const DecoderWeights& weights,
        int max_tokens = 16);

    // max_prefill_tokens controls per-call prefill and layer scratch capacity.
    DecoderLayer(
        cublasHandle_t handle,
        const DecoderWeights& weights,
        int max_tokens,
        int max_prefill_tokens);

    DecoderLayer(
        cublasHandle_t handle,
        const DecoderWeightsFP16& weights,
        int max_tokens = 16);

    DecoderLayer(
        cublasHandle_t handle,
        const DecoderWeightsFP16& weights,
        int max_tokens,
        int max_prefill_tokens);

    DecoderLayer(const DecoderLayer&) = delete;
    DecoderLayer& operator=(const DecoderLayer&) = delete;

    // Input/output: GPU [tokens, 896]. Decode requires tokens == 1;
    // prefill applies causal attention to the appended token batch.
    template <typename T>
    void forward(
        const T* x,
        T* output,
        int tokens,
        bool decode,
        const int* device_position = nullptr,
        const int* device_cache_length = nullptr,
        cudaStream_t stream = nullptr);

    void commit_decode();

    void reset();

    int cache_length() const;

private:
    template <typename T>
    void run(
        const T* x,
        T* output,
        int tokens,
        const DecoderWeightsT<T>& weights,
        bool decode,
        const int* device_position = nullptr,
        const int* device_cache_length = nullptr,
        cudaStream_t stream = nullptr);

    cublasHandle_t handle_;
    DecoderWeights weights_{};
    DecoderWeightsFP16 weights_fp16_{};
    AttentionLayer attention_;
    int max_prefill_tokens_;

    // Persistent GPU activation buffers
    CudaBuffer norm_;
    CudaBuffer attn_out_;
    CudaBuffer hidden_;
    CudaBuffer mlp_norm_;
    CudaBuffer gate_;
    CudaBuffer activated_;
    CudaBuffer mlp_out_;
};

extern template void DecoderLayer::forward<float>(
    const float* x,
    float* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream);

extern template void DecoderLayer::forward<__half>(
    const __half* x,
    __half* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream);

} // namespace edgeinfer
