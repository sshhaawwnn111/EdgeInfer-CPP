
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
        const float* wq,
        const float* wk,
        const float* wv,
        const float* wo,
        const float* bq,
        const float* bk,
        const float* bv,
        int max_tokens = 16);

    // max_prefill_tokens limits per-call prefill size and scratch storage.
    AttentionLayer(
        cublasHandle_t handle,
        const float* wq,
        const float* wk,
        const float* wv,
        const float* wo,
        const float* bq,
        const float* bk,
        const float* bv,
        int max_tokens,
        int max_prefill_tokens);

    AttentionLayer(
        cublasHandle_t handle,
        const __half* wq,
        const __half* wk,
        const __half* wv,
        const __half* wo,
        const __half* bq,
        const __half* bk,
        const __half* bv,
        int max_tokens = 16);

    AttentionLayer(
        cublasHandle_t handle,
        const __half* wq,
        const __half* wk,
        const __half* wv,
        const __half* wo,
        const __half* bq,
        const __half* bk,
        const __half* bv,
        int max_tokens,
        int max_prefill_tokens);

    AttentionLayer(const AttentionLayer&) = delete;
    AttentionLayer& operator=(const AttentionLayer&) = delete;

    // x:      device FP32 [896]
    // output: device FP32 [896]
    //
    // Uses default CUDA stream.
    void forward(const float* x, float* output);

    // FP16 input/output: device [896].
    void forward(const __half* x, __half* output);

    // x/output: device FP32 [tokens, 896].
    // Prefills multiple consecutive tokens in one call.
    void prefill(
        const float* x,
        float* output,
        int tokens
    );

    // FP16 input/output: device [tokens, 896].
    void prefill(
        const __half* x,
        __half* output,
        int tokens
    );

    void reset();

    int cache_length() const;

private:
    // Handle, weights, and biases are borrowed, not owned.
    cublasHandle_t handle_;
    const float* wq_ = nullptr;
    const float* wk_ = nullptr;
    const float* wv_ = nullptr;
    const float* wo_ = nullptr;
    const float* bq_ = nullptr;
    const float* bk_ = nullptr;
    const float* bv_ = nullptr;
    const __half* wq_fp16_ = nullptr;
    const __half* wk_fp16_ = nullptr;
    const __half* wv_fp16_ = nullptr;
    const __half* wo_fp16_ = nullptr;
    const __half* bq_fp16_ = nullptr;
    const __half* bk_fp16_ = nullptr;
    const __half* bv_fp16_ = nullptr;

    int max_prefill_tokens_;
    KVCache cache_;

    // Persistent activation buffers.
    CudaBuffer q_;
    CudaBuffer k_;
    CudaBuffer v_;
    CudaBuffer rq_;
    CudaBuffer rk_;
    CudaBuffer context_;
};

} // namespace edgeinfer
