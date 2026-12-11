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

void run_rmsnorm(
    const float* x, const float* gamma, float* out,
    int tokens, int features
) {
    rmsnorm_fp32(x, gamma, out, tokens, features);
}

void run_rmsnorm(
    const __half* x, const __half* gamma, __half* out,
    int tokens, int features
) {
    rmsnorm_fp16(x, gamma, out, tokens, features);
}

void run_residual(
    const float* x, const float* residual,
    float* out, int elements
) {
    residual_add_fp32(x, residual, out, elements);
}

void run_residual(
    const __half* x, const __half* residual,
    __half* out, int elements
) {
    residual_add_fp16(x, residual, out, elements);
}

void run_linear(
    cublasHandle_t handle,
    const float* x, const float* weights, float* out,
    int tokens, int input_features, int output_features
) {
    linear_fp32(
        handle, x, weights, out,
        tokens, input_features, output_features);
}

void run_linear(
    cublasHandle_t handle,
    const __half* x, const __half* weights, __half* out,
    int tokens, int input_features, int output_features
) {
    linear_fp16(
        handle, x, weights, out,
        tokens, input_features, output_features);
}

void run_silu_mul(
    const float* gate_up, float* out,
    int tokens, int features
) {
    silu_mul_interleaved_fp32(
        gate_up, out, tokens, features);
}

void run_silu_mul(
    const __half* gate_up, __half* out,
    int tokens, int features
) {
    silu_mul_interleaved_fp16(
        gate_up, out, tokens, features);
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
          weights.wqkv,
          weights.bqkv,
          weights.wo,
          max_tokens,
          max_prefill_tokens),
      max_prefill_tokens_(max_prefill_tokens),
      norm_(activation_buffer_bytes(max_prefill_tokens_, H)),
      attn_out_(activation_buffer_bytes(max_prefill_tokens_, H)),
      hidden_(activation_buffer_bytes(max_prefill_tokens_, H)),
      mlp_norm_(activation_buffer_bytes(max_prefill_tokens_, H)),
      gate_(activation_buffer_bytes(max_prefill_tokens_, 2 * M)),
      activated_(activation_buffer_bytes(max_prefill_tokens_, M)),
      mlp_out_(activation_buffer_bytes(max_prefill_tokens_, H))
{
    if (!handle_ ||
        !weights_.input_norm ||
        !weights_.post_norm ||
        !weights_.wqkv ||
        !weights_.bqkv ||
        !weights_.w_gate_up ||
        !weights_.wo ||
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
          weights.wqkv,
          weights.bqkv,
          weights.wo,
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
          max_prefill_tokens_, 2 * M, sizeof(__half))),
      activated_(activation_buffer_bytes(
          max_prefill_tokens_, M, sizeof(__half))),
      mlp_out_(activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half)))
{
    if (!handle_ ||
        !weights_fp16_.input_norm ||
        !weights_fp16_.post_norm ||
        !weights_fp16_.wqkv ||
        !weights_fp16_.bqkv ||
        !weights_fp16_.w_gate_up ||
        !weights_fp16_.wo ||
        !weights_fp16_.w_down) {
        throw std::invalid_argument(
            "Invalid FP16 DecoderLayer weights");
    }
}

void DecoderLayer::forward(
    const float* x,
    float* output,
    int tokens,
    bool decode
) {
    if (!x || !output) {
        throw std::invalid_argument("Null tensor");
    }

    if (!weights_.input_norm) {
        throw std::invalid_argument(
            "FP32 forward used with FP16 DecoderLayer");
    }

    run(x, output, tokens, weights_, decode);
}

void DecoderLayer::forward(
    const __half* x,
    __half* output,
    int tokens,
    bool decode
) {
    if (!x || !output) {
        throw std::invalid_argument("Null FP16 tensor");
    }

    if (!weights_fp16_.input_norm) {
        throw std::invalid_argument(
            "FP16 forward used with FP32 DecoderLayer");
    }

    run(x, output, tokens, weights_fp16_, decode);
}

template <typename T>
void DecoderLayer::run(
    const T* x,
    T* output,
    int tokens,
    const DecoderWeightsT<T>& weights,
    bool decode
) {
    if (tokens <= 0 || tokens > max_prefill_tokens_) {
        throw std::out_of_range(
            "Token count exceeds DecoderLayer capacity");
    }
    if (decode && tokens != 1) {
        throw std::invalid_argument(
            "DecoderLayer decode requires exactly one token");
    }

    run_rmsnorm(
        x, weights.input_norm, norm_.as<T>(), tokens, H);

    attention_.forward(
        norm_.as<T>(), attn_out_.as<T>(), tokens, decode);

    const int hidden_elements = tokens * H;
    run_residual(
        x, attn_out_.as<T>(), hidden_.as<T>(), hidden_elements);

    run_rmsnorm(
        hidden_.as<T>(), weights.post_norm,
        mlp_norm_.as<T>(), tokens, H);

    run_linear(
        handle_, mlp_norm_.as<T>(), weights.w_gate_up,
        gate_.as<T>(), tokens, H, 2 * M);

    run_silu_mul(
        gate_.as<T>(), activated_.as<T>(), tokens, M);

    run_linear(
        handle_, activated_.as<T>(), weights.w_down,
        mlp_out_.as<T>(), tokens, M, H);

    run_residual(
        hidden_.as<T>(), mlp_out_.as<T>(),
        output, hidden_elements);

    CUDA_CHECK(cudaDeviceSynchronize());
}

void DecoderLayer::reset() {
    attention_.reset();
}

int DecoderLayer::cache_length() const {
    return attention_.cache_length();
}

} // namespace edgeinfer
