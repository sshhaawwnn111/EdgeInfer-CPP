
#pragma once

#include "edgeinfer/runtime/kv_cache.h"
#include "edgeinfer/core/cuda_buffer.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>

namespace edgeinfer {

// Qwen2.5-0.5B dimensions.
// FP32 and FP16 attention with single-token decode and batched prefill.
class AttentionLayer {
public:
    static constexpr int HIDDEN = 896;
    static constexpr int Q_HEADS = 14;
    static constexpr int KV_HEADS = 2;
    static constexpr int HEAD_DIM = 64;
    static constexpr int KV_SIZE = KV_HEADS * HEAD_DIM;

    AttentionLayer(
        cublasHandle_t handle,
        const float* wqkv,
        const float* bqkv,
        const float* wo,
        int max_tokens = 16);

    // max_prefill_tokens limits per-call prefill size and scratch storage.
    AttentionLayer(
        cublasHandle_t handle,
        const float* wqkv,
        const float* bqkv,
        const float* wo,
        int max_tokens,
        int max_prefill_tokens);

    AttentionLayer(
        cublasHandle_t handle,
        const __half* wqkv,
        const __half* bqkv,
        const __half* wo,
        int max_tokens = 16);

    AttentionLayer(
        cublasHandle_t handle,
        const __half* wqkv,
        const __half* bqkv,
        const __half* wo,
        int max_tokens,
        int max_prefill_tokens);

    AttentionLayer(const AttentionLayer&) = delete;
    AttentionLayer& operator=(const AttentionLayer&) = delete;

    // input/output: device [tokens, 896]. Decode requires tokens == 1;
    // prefill uses causal attention across the appended token batch.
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
        bool decode,
        const int* device_position = nullptr,
        const int* device_cache_length = nullptr,
        cudaStream_t stream = nullptr);

    cublasHandle_t handle_;
    const float* wqkv_ = nullptr;
    const float* bqkv_ = nullptr;
    const float* wo_ = nullptr;
    const __half* wqkv_fp16_ = nullptr;
    const __half* bqkv_fp16_ = nullptr;
    const __half* wo_fp16_ = nullptr;

    int max_prefill_tokens_;
    KVCache cache_;

    // Persistent activation buffers.
    CudaBuffer q_;
    CudaBuffer k_;
    CudaBuffer v_;
    CudaBuffer qkv_;
    CudaBuffer rq_;
    CudaBuffer rk_;
    CudaBuffer context_;
};

extern template void AttentionLayer::forward<float>(
    const float* x,
    float* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream);

extern template void AttentionLayer::forward<__half>(
    const __half* x,
    __half* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream);

} // namespace edgeinfer
