#include "edgeinfer/model/decoder_layer.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/kernels/transformer_ops.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace edgeinfer {

namespace {

constexpr int DEFAULT_PREFILL_TOKENS = 16;

std::size_t activation_buffer_bytes(
    int tokens,
    int features,
    std::size_t element_size = sizeof(float)
) {
    return static_cast<std::size_t>(tokens) *
           static_cast<std::size_t>(features) * element_size;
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

DecoderLayer::DecoderLayer(
    cublasHandle_t handle,
    const DecoderWeightsFP16& weights,
    int max_tokens
)
    : DecoderLayer(
          handle, weights, max_tokens,
          std::min(max_tokens, DEFAULT_PREFILL_TOKENS))
{}

DecoderLayer::DecoderLayer(
    cublasHandle_t handle,
    const DecoderWeightsFP16& weights,
    int max_tokens,
    int max_prefill_tokens
)
    : handle_(handle),
      weights_fp16_(weights),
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
      norm_(activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half))),
      attn_out_(activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half))),
      hidden_(activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half))),
      mlp_norm_(activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half))),
      gate_(activation_buffer_bytes(
          max_prefill_tokens_, M, sizeof(__half))),
      up_(activation_buffer_bytes(
          max_prefill_tokens_, M, sizeof(__half))),
      activated_(activation_buffer_bytes(
          max_prefill_tokens_, M, sizeof(__half))),
      mlp_out_(activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half)))
{
    if (!handle_ ||
        !weights_fp16_.input_norm ||
        !weights_fp16_.post_norm ||
        !weights_fp16_.w_gate ||
        !weights_fp16_.w_up ||
        !weights_fp16_.w_down) {
        throw std::invalid_argument(
            "Invalid FP16 DecoderLayer weights");
    }
}

void DecoderLayer::forward(
    const float* x,
    float* output
) {
    if (!x || !output)
        throw std::invalid_argument("Null tensor");

    if (!weights_.input_norm) {
        throw std::invalid_argument(
            "FP32 forward used with FP16 DecoderLayer");
    }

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

void DecoderLayer::forward(
    const __half* x,
    __half* output
) {
    if (!x || !output) {
        throw std::invalid_argument("Null FP16 tensor");
    }

    if (!weights_fp16_.input_norm) {
        throw std::invalid_argument(
            "FP16 forward used with FP32 DecoderLayer");
    }

    rmsnorm_fp16(
        x,
        weights_fp16_.input_norm,
        norm_.as<__half>(),
        H);

    attention_.forward(
        norm_.as<__half>(),
        attn_out_.as<__half>());

    residual_add_fp16(
        x,
        attn_out_.as<__half>(),
        hidden_.as<__half>(),
        H);

    rmsnorm_fp16(
        hidden_.as<__half>(),
        weights_fp16_.post_norm,
        mlp_norm_.as<__half>(),
        H);

    linear_fp16(
        handle_,
        mlp_norm_.as<__half>(),
        weights_fp16_.w_gate,
        gate_.as<__half>(),
        1, H, M);

    linear_fp16(
        handle_,
        mlp_norm_.as<__half>(),
        weights_fp16_.w_up,
        up_.as<__half>(),
        1, H, M);

    silu_mul_fp16(
        gate_.as<__half>(),
        up_.as<__half>(),
        activated_.as<__half>(),
        M);

    linear_fp16(
        handle_,
        activated_.as<__half>(),
        weights_fp16_.w_down,
        mlp_out_.as<__half>(),
        1, M, H);

    residual_add_fp16(
        hidden_.as<__half>(),
        mlp_out_.as<__half>(),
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

    if (!weights_.input_norm) {
        throw std::invalid_argument(
            "FP32 prefill used with FP16 DecoderLayer");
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

void DecoderLayer::prefill(
    const __half* x,
    __half* output,
    int tokens
) {
    if (!x || !output || tokens <= 0) {
        throw std::invalid_argument(
            "Invalid FP16 DecoderLayer prefill arguments");
    }

    if (!weights_fp16_.input_norm) {
        throw std::invalid_argument(
            "FP16 prefill used with FP32 DecoderLayer");
    }

    if (tokens > max_prefill_tokens_) {
        throw std::out_of_range(
            "Prefill chunk exceeds configured capacity");
    }

    rmsnorm_batch_fp16(
        x,
        weights_fp16_.input_norm,
        norm_.as<__half>(),
        tokens,
        H);

    attention_.prefill(
        norm_.as<__half>(),
        attn_out_.as<__half>(),
        tokens);

    residual_add_fp16(
        x,
        attn_out_.as<__half>(),
        hidden_.as<__half>(),
        tokens * H);

    rmsnorm_batch_fp16(
        hidden_.as<__half>(),
        weights_fp16_.post_norm,
        mlp_norm_.as<__half>(),
        tokens,
        H);

    linear_fp16(
        handle_,
        mlp_norm_.as<__half>(),
        weights_fp16_.w_gate,
        gate_.as<__half>(),
        tokens, H, M);

    linear_fp16(
        handle_,
        mlp_norm_.as<__half>(),
        weights_fp16_.w_up,
        up_.as<__half>(),
        tokens, H, M);

    silu_mul_fp16(
        gate_.as<__half>(),
        up_.as<__half>(),
        activated_.as<__half>(),
        tokens * M);

    linear_fp16(
        handle_,
        activated_.as<__half>(),
        weights_fp16_.w_down,
        mlp_out_.as<__half>(),
        tokens, M, H);

    residual_add_fp16(
        hidden_.as<__half>(),
        mlp_out_.as<__half>(),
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
