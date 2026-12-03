
#pragma once

#include "edgeinfer/kernels/transformer_ops.h"
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/kernels/rope.h"
#include "edgeinfer/kernels/attention.h"
#include "edgeinfer/runtime/kv_cache.h"
#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/core/cuda_check.h"

#include <stdexcept>

namespace edgeinfer {

// Qwen2.5-0.5B dimensions.
// Single-token FP32 attention with Q/K/V projection biases.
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
        int max_tokens = 16
    )
        : handle_(handle),
          wq_(wq), wk_(wk), wv_(wv), wo_(wo),
          bq_(bq), bk_(bk), bv_(bv),
          cache_(max_tokens, KV_HEADS, HEAD_DIM),
          q_(HIDDEN * sizeof(float)),
          k_(KV_SIZE * sizeof(float)),
          v_(KV_SIZE * sizeof(float)),
          rq_(HIDDEN * sizeof(float)),
          rk_(KV_SIZE * sizeof(float)),
          context_(HIDDEN * sizeof(float))
    {
        if (!handle_ || !wq_ || !wk_ || !wv_ || !wo_ || !bq_ || !bk_ || !bv_) {
            throw std::invalid_argument(
                "Invalid AttentionLayer arguments");
        }

        if (max_tokens < 1 || max_tokens > 16) {
            throw std::invalid_argument(
                "Current GQA supports 1..16 tokens");
        }
    }

    AttentionLayer(const AttentionLayer&) = delete;
    AttentionLayer& operator=(const AttentionLayer&) = delete;

    // x:      device FP32 [896]
    // output: device FP32 [896]
    //
    // Uses default CUDA stream.
    void forward(const float* x, float* output) {
        if (!x || !output) {
            throw std::invalid_argument("Null tensor");
        }

        if (cache_.length() >= cache_.capacity()) {
            throw std::out_of_range("Attention cache full");
        }

        int position = cache_.length();

        // 1. Q/K/V projections
        // Desired row-major:
        // Y[tokens, out] = X[tokens, in] * W[out, in]^T
        // input wq_ no need to, as it will be transposed in cuBLAS col-major GEMM.
        linear_fp32(
            handle_, x, wq_, q_.as<float>(),
            1, HIDDEN, HIDDEN);

        linear_fp32(
            handle_, x, wk_, k_.as<float>(),
            1, HIDDEN, KV_SIZE);

        linear_fp32(
            handle_, x, wv_, v_.as<float>(),
            1, HIDDEN, KV_SIZE);

        // Qwen2.5 Q/K/V projection bias
        bias_add_fp32(
            q_.as<float>(), bq_, HIDDEN);

        bias_add_fp32(
            k_.as<float>(), bk_, KV_SIZE);

        bias_add_fp32(
            v_.as<float>(), bv_, KV_SIZE);


        // 2. Apply RoPE to Q and K
        apply_rope(
            q_.as<float>(), rq_.as<float>(),
            Q_HEADS, HEAD_DIM, position);

        apply_rope(
            k_.as<float>(), rk_.as<float>(),
            KV_HEADS, HEAD_DIM, position);

        // 3. Append K/V to cache
        cache_.append(
            rk_.as<float>(),
            v_.as<float>(),
            1);

        // 4. GQA decode
        gqa_decode(
            rq_.as<float>(),
            cache_.keys(),
            cache_.values(),
            context_.as<float>(),
            Q_HEADS, KV_HEADS, HEAD_DIM,
            cache_.length());

        // 5. Output projection
        linear_fp32(
            handle_, context_.as<float>(), wo_, output,
            1, HIDDEN, HIDDEN);

        // Detect launch/execution failures in this
        // correctness-first synchronous version.
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void reset() {
        cache_.reset();
    }

    int cache_length() const {
        return cache_.length();
    }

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
