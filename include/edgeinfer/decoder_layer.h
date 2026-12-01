
#pragma once

#include "edgeinfer/attention_layer.h"
#include "edgeinfer/transformer_ops.h"

#include <stdexcept>

namespace edgeinfer {

// All weights are borrowed GPU FP32 pointers.
// The caller must keep them alive longer than this layer.
struct DecoderWeights {
    const float* input_norm;
    const float* post_norm;

    const float* wq;
    const float* wk;
    const float* wv;
    const float* wo;

    const float* bq;
    const float* bk;
    const float* bv;

    const float* w_gate;
    const float* w_up;
    const float* w_down;
};

class DecoderLayer {
public:
    static constexpr int H = 896;
    static constexpr int M = 4864;

    DecoderLayer(
        cublasHandle_t handle,
        const DecoderWeights& weights,
        int max_tokens = 16
    )
        : handle_(handle),
          weights_(weights),
          attention_(
              handle,
              weights.wq,
              weights.wk,
              weights.wv,
              weights.wo,
              weights.bq,
              weights.bk,
              weights.bv,
              max_tokens),
          norm_(H * sizeof(float)),
          attn_out_(H * sizeof(float)),
          hidden_(H * sizeof(float)),
          mlp_norm_(H * sizeof(float)),
          gate_(M * sizeof(float)),
          up_(M * sizeof(float)),
          activated_(M * sizeof(float)),
          mlp_out_(H * sizeof(float))
    {
        if (!handle_ ||
            !weights_.input_norm ||
            !weights_.post_norm ||
            !weights_.w_gate ||
            !weights_.w_up ||
            !weights_.w_down) {
            throw std::invalid_argument(
                "Invalid DecoderLayer weights");
        }
    }

    DecoderLayer(const DecoderLayer&) = delete;
    DecoderLayer& operator=(const DecoderLayer&) = delete;

    // Input/output: GPU FP32 [896].
    // One token per call.
    void forward(const float* x, float* output) {
        if (!x || !output)
            throw std::invalid_argument("Null tensor");

        // 1. Input RMSNorm
        rmsnorm_fp32(
            x,
            weights_.input_norm,
            norm_.as<float>(),
            H);

        // 2. Self Attention, including Q/K/V bias
        attention_.forward(
            norm_.as<float>(),
            attn_out_.as<float>());

        // 3. First residual connection
        residual_add_fp32(
            x,
            attn_out_.as<float>(),
            hidden_.as<float>(),
            H);

        // 4. Post-attention RMSNorm
        rmsnorm_fp32(
            hidden_.as<float>(),
            weights_.post_norm,
            mlp_norm_.as<float>(),
            H);

        // 5. Gate and Up projections
        linear_fp32(
            handle_,
            mlp_norm_.as<float>(),
            weights_.w_gate,
            gate_.as<float>(),
            1, H, M);

        linear_fp32(
            handle_,
            mlp_norm_.as<float>(),
            weights_.w_up,
            up_.as<float>(),
            1, H, M);

        // 6. SwiGLU
        silu_mul_fp32(
            gate_.as<float>(),
            up_.as<float>(),
            activated_.as<float>(),
            M);

        // 7. Down projection
        linear_fp32(
            handle_,
            activated_.as<float>(),
            weights_.w_down,
            mlp_out_.as<float>(),
            1, M, H);

        // 8. Second residual connection
        residual_add_fp32(
            hidden_.as<float>(),
            mlp_out_.as<float>(),
            output,
            H);

        // Correctness-first synchronization.
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void reset() {
        attention_.reset();
    }

    int cache_length() const {
        return attention_.cache_length();
    }

private:
    cublasHandle_t handle_;
    DecoderWeights weights_;
    AttentionLayer attention_;

    // Persistent GPU activation buffers
    CudaBuffer norm_;
    CudaBuffer attn_out_;
    CudaBuffer hidden_;
    CudaBuffer mlp_norm_;
    CudaBuffer gate_;
    CudaBuffer up_;
    CudaBuffer activated_;
    CudaBuffer mlp_out_;
};

} // namespace edgeinfer
