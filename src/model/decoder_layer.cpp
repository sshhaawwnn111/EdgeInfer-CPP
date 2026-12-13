#include "edgeinfer/model/decoder_layer.h"

#include "edgeinfer/model/typed_ops.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace edgeinfer {

namespace {

constexpr int DEFAULT_PREFILL_TOKENS = 16;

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
      norm_(model_detail::activation_buffer_bytes(max_prefill_tokens_, H)),
      attn_out_(model_detail::activation_buffer_bytes(max_prefill_tokens_, H)),
      hidden_(model_detail::activation_buffer_bytes(max_prefill_tokens_, H)),
      mlp_norm_(model_detail::activation_buffer_bytes(max_prefill_tokens_, H)),
      gate_(model_detail::activation_buffer_bytes(max_prefill_tokens_, 2 * M)),
      activated_(model_detail::activation_buffer_bytes(max_prefill_tokens_, M)),
      mlp_out_(model_detail::activation_buffer_bytes(max_prefill_tokens_, H))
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
      norm_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half))),
      attn_out_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half))),
      hidden_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half))),
      mlp_norm_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, H, sizeof(__half))),
      gate_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, 2 * M, sizeof(__half))),
      activated_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, M, sizeof(__half))),
      mlp_out_(model_detail::activation_buffer_bytes(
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

template <typename T>
void DecoderLayer::forward(
    const T* x,
    T* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream
) {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, __half>);

    if (!x || !output) {
        throw std::invalid_argument("Null tensor");
    }

    if constexpr (std::is_same_v<T, float>) {
        if (!weights_.input_norm) {
            throw std::invalid_argument(
                "FP32 forward used with FP16 DecoderLayer");
        }
        run(x, output, tokens, weights_, decode,
            device_position, device_cache_length, stream);
    } else {
        if (!weights_fp16_.input_norm) {
            throw std::invalid_argument(
                "FP16 forward used with FP32 DecoderLayer");
        }
        run(x, output, tokens, weights_fp16_, decode,
            device_position, device_cache_length, stream);
    }
}

void DecoderLayer::commit_decode() {
    attention_.commit_decode();
}

template <typename T>
void DecoderLayer::run(
    const T* x,
    T* output,
    int tokens,
    const DecoderWeightsT<T>& weights,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream
) {
    if (tokens <= 0 || tokens > max_prefill_tokens_) {
        throw std::out_of_range(
            "Token count exceeds DecoderLayer capacity");
    }
    if (decode && tokens != 1) {
        throw std::invalid_argument(
            "DecoderLayer decode requires exactly one token");
    }

    model_detail::rmsnorm(
        x, weights.input_norm, norm_.as<T>(), tokens, H, stream);

    attention_.forward(
        norm_.as<T>(), attn_out_.as<T>(), tokens, decode,
        device_position, device_cache_length, stream);

    const int hidden_elements = tokens * H;
    model_detail::residual_add(
        x, attn_out_.as<T>(), hidden_.as<T>(),
        hidden_elements, stream);

    model_detail::rmsnorm(
        hidden_.as<T>(), weights.post_norm,
        mlp_norm_.as<T>(), tokens, H, stream);

    model_detail::linear(
        handle_, mlp_norm_.as<T>(), weights.w_gate_up,
        gate_.as<T>(), tokens, H, 2 * M);

    model_detail::silu_mul_interleaved(
        gate_.as<T>(), activated_.as<T>(), tokens, M, stream);

    model_detail::linear(
        handle_, activated_.as<T>(), weights.w_down,
        mlp_out_.as<T>(), tokens, M, H);

    model_detail::residual_add(
        hidden_.as<T>(), mlp_out_.as<T>(),
        output, hidden_elements, stream);

}

void DecoderLayer::reset() {
    attention_.reset();
}

int DecoderLayer::cache_length() const {
    return attention_.cache_length();
}

template void DecoderLayer::forward<float>(
    const float* x,
    float* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream);

template void DecoderLayer::forward<__half>(
    const __half* x,
    __half* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream);

} // namespace edgeinfer
