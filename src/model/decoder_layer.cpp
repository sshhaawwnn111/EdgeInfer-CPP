#include "edgeinfer/model/decoder_layer.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/kernels/transformer_ops.h"

#include <stdexcept>

namespace edgeinfer {

DecoderLayer::DecoderLayer(
    cublasHandle_t handle,
    const DecoderWeights& weights,
    int max_tokens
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

void DecoderLayer::forward(
    const float* x,
    float* output
) {
    if (!x || !output)
        throw std::invalid_argument("Null tensor");

    rmsnorm_fp32(
        x,
        weights_.input_norm,
        norm_.as<float>(),
        H);

    attention_.forward(
        norm_.as<float>(),
        attn_out_.as<float>());

    residual_add_fp32(
        x,
        attn_out_.as<float>(),
        hidden_.as<float>(),
        H);

    rmsnorm_fp32(
        hidden_.as<float>(),
        weights_.post_norm,
        mlp_norm_.as<float>(),
        H);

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

    silu_mul_fp32(
        gate_.as<float>(),
        up_.as<float>(),
        activated_.as<float>(),
        M);

    linear_fp32(
        handle_,
        activated_.as<float>(),
        weights_.w_down,
        mlp_out_.as<float>(),
        1, M, H);

    residual_add_fp32(
        hidden_.as<float>(),
        mlp_out_.as<float>(),
        output,
        H);

    CUDA_CHECK(cudaDeviceSynchronize());
}

void DecoderLayer::reset() {
    attention_.reset();
}

int DecoderLayer::cache_length() const {
    return attention_.cache_length();
}

} // namespace edgeinfer
