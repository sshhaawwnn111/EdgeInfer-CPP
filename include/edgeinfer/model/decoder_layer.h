
#pragma once

#include "edgeinfer/model/attention_layer.h"
#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/kernels/linear.h"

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

struct DecoderWeightsFP16 {
    const __half* input_norm;
    const __half* post_norm;

    const __half* wq;
    const __half* wk;
    const __half* wv;
    const __half* wo;

    const __half* bq;
    const __half* bk;
    const __half* bv;

    const __half* w_gate;
    const __half* w_up;
    const __half* w_down;
};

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

    // Input/output: GPU FP32 [896].
    // One token per call.
    void forward(const float* x, float* output);

    // Input/output: GPU FP16 [896].
    void forward(const __half* x, __half* output);

    // Input/output: GPU FP32 [tokens, 896].
    // tokens must not exceed the configured prefill chunk size.
    void prefill(const float* x, float* output, int tokens);

    // Input/output: GPU FP16 [tokens, 896].
    void prefill(
        const __half* x,
        __half* output,
        int tokens);

    void reset();

    int cache_length() const;

private:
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
    CudaBuffer up_;
    CudaBuffer activated_;
    CudaBuffer mlp_out_;
};

} // namespace edgeinfer
