
#pragma once

#include "edgeinfer/runtime/kv_cache.h"
#include "edgeinfer/core/cuda_buffer.h"

#include <cublas_v2.h>

namespace edgeinfer {

// Qwen2.5-0.5B dimensions.
// FP32 attention with single-token decode and batched prefill.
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

    AttentionLayer(const AttentionLayer&) = delete;
    AttentionLayer& operator=(const AttentionLayer&) = delete;

    // x:      device FP32 [896]
    // output: device FP32 [896]
    //
    // Uses default CUDA stream.
    void forward(const float* x, float* output);

    // x/output: device FP32 [tokens, 896].
    // Prefills multiple consecutive tokens in one call.
    void prefill(
        const float* x,
        float* output,
        int tokens
    );

    void reset();

    int cache_length() const;

private:
    // Handle, weights, and biases are borrowed, not owned.
    cublasHandle_t handle_;
    const float* wq_;
    const float* wk_;
    const float* wv_;
    const float* wo_;
    const float* bq_;
    const float* bk_;
    const float* bv_;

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
