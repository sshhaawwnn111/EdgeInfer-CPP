#include "edgeinfer/model/decoder_layer.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/kernels/transformer_ops.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace edgeinfer {

namespace {

constexpr int DEFAULT_PREFILL_TOKENS = 16;

std::size_t activation_buffer_bytes(int tokens, int features) {
    return static_cast<std::size_t>(tokens) *
           static_cast<std::size_t>(features) * sizeof(float);
}

} // namespace

DecoderLayer::DecoderLayer(
    cublasHandle_t handle,
    const DecoderWeights& weights,
    int max_tokens
)
    : DecoderLayer(
          handle, weights, max_tokens,
          std::min(max_tokens, DEFAULT_PREFILL_TOKENS))
{}

DecoderLayer::DecoderLayer(
    cublasHandle_t handle,
    const DecoderWeights& weights,
    int max_tokens,
    int max_prefill_tokens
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
          max_tokens,
          max_prefill_tokens),
      max_prefill_tokens_(max_prefill_tokens),
      norm_(activation_buffer_bytes(max_prefill_tokens_, H)),
      attn_out_(activation_buffer_bytes(max_prefill_tokens_, H)),
      hidden_(activation_buffer_bytes(max_prefill_tokens_, H)),
      mlp_norm_(activation_buffer_bytes(max_prefill_tokens_, H)),
      gate_(activation_buffer_bytes(max_prefill_tokens_, M)),
      up_(activation_buffer_bytes(max_prefill_tokens_, M)),
      activated_(activation_buffer_bytes(max_prefill_tokens_, M)),
      mlp_out_(activation_buffer_bytes(max_prefill_tokens_, H))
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

void DecoderLayer::prefill(
    const float* x,
    float* output,
    int tokens
) {
    if (!x || !output || tokens <= 0) {
        throw std::invalid_argument(
            "Invalid DecoderLayer prefill arguments");
    }

    if (tokens > max_prefill_tokens_) {
        throw std::out_of_range(
            "Prefill chunk exceeds configured capacity");
    }

    rmsnorm_batch_fp32(
        x,
        weights_.input_norm,
        norm_.as<float>(),
        tokens,
        H);

    attention_.prefill(
        norm_.as<float>(),
        attn_out_.as<float>(),
        tokens);

    residual_add_fp32(
        x,
        attn_out_.as<float>(),
        hidden_.as<float>(),
        tokens * H);

    rmsnorm_batch_fp32(
        hidden_.as<float>(),
        weights_.post_norm,
        mlp_norm_.as<float>(),
        tokens,
        H);

    linear_fp32(
        handle_,
        mlp_norm_.as<float>(),
        weights_.w_gate,
        gate_.as<float>(),
        tokens, H, M);

    linear_fp32(
        handle_,
        mlp_norm_.as<float>(),
        weights_.w_up,
        up_.as<float>(),
        tokens, H, M);

    silu_mul_fp32(
        gate_.as<float>(),
        up_.as<float>(),
        activated_.as<float>(),
        tokens * M);

    linear_fp32(
        handle_,
        activated_.as<float>(),
        weights_.w_down,
        mlp_out_.as<float>(),
        tokens, M, H);

    residual_add_fp32(
        hidden_.as<float>(),
        mlp_out_.as<float>(),
        output,
        tokens * H);

    CUDA_CHECK(cudaDeviceSynchronize());
}

void DecoderLayer::reset() {
    attention_.reset();
}

int DecoderLayer::cache_length() const {
    return attention_.cache_length();
}

} // namespace edgeinfer
