#include "edgeinfer/model/attention_layer.h"

#include "edgeinfer/model/typed_ops.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace edgeinfer {

namespace {

constexpr int DEFAULT_PREFILL_TOKENS = 16;

int validate_prefill_tokens(int max_tokens, int max_prefill_tokens) {
    if (max_tokens < 1 || max_tokens > 128) {
        throw std::invalid_argument(
            "Current GQA supports 1..128 tokens");
    }

    if (max_prefill_tokens < 1 ||
        max_prefill_tokens > max_tokens) {
        throw std::invalid_argument(
            "Prefill chunk size must be within the context limit");
    }

    return max_prefill_tokens;
}

} // namespace

AttentionLayer::AttentionLayer(
    cublasHandle_t handle,
    const float* wqkv,
    const float* bqkv,
    const float* wo,
    int max_tokens
)
    : AttentionLayer(
          handle, wqkv, bqkv, wo,
          max_tokens,
          std::min(max_tokens, DEFAULT_PREFILL_TOKENS))
{}

AttentionLayer::AttentionLayer(
    cublasHandle_t handle,
    const float* wqkv,
    const float* bqkv,
    const float* wo,
    int max_tokens,
    int max_prefill_tokens
)
    : handle_(handle),
      wqkv_(wqkv), bqkv_(bqkv),
      wo_(wo),
      max_prefill_tokens_(
          validate_prefill_tokens(max_tokens, max_prefill_tokens)),
      cache_(max_tokens, KV_HEADS, HEAD_DIM),
      q_(model_detail::activation_buffer_bytes(max_prefill_tokens_, HIDDEN)),
      k_(model_detail::activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      v_(model_detail::activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      qkv_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN + 2 * KV_SIZE)),
      rq_(model_detail::activation_buffer_bytes(max_prefill_tokens_, HIDDEN)),
      rk_(model_detail::activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      context_(model_detail::activation_buffer_bytes(max_prefill_tokens_, HIDDEN))
{
    if (!handle_ || !wqkv_ || !bqkv_ || !wo_) {
        throw std::invalid_argument(
            "Invalid fused AttentionLayer weights");
    }
}

AttentionLayer::AttentionLayer(
    cublasHandle_t handle,
    const __half* wqkv,
    const __half* bqkv,
    const __half* wo,
    int max_tokens
)
    : AttentionLayer(
          handle, wqkv, bqkv, wo,
          max_tokens,
          std::min(max_tokens, DEFAULT_PREFILL_TOKENS))
{}

AttentionLayer::AttentionLayer(
    cublasHandle_t handle,
    const __half* wqkv,
    const __half* bqkv,
    const __half* wo,
    int max_tokens,
    int max_prefill_tokens
)
    : handle_(handle),
      wqkv_fp16_(wqkv), bqkv_fp16_(bqkv),
      wo_fp16_(wo),
      max_prefill_tokens_(
          validate_prefill_tokens(max_tokens, max_prefill_tokens)),
      cache_(
          max_tokens, KV_HEADS, HEAD_DIM,
          KVCacheStorageType::FP16),
      q_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN, sizeof(__half))),
      k_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, KV_SIZE, sizeof(__half))),
      v_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, KV_SIZE, sizeof(__half))),
      qkv_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN + 2 * KV_SIZE,
          sizeof(__half))),
      rq_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN, sizeof(__half))),
      rk_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, KV_SIZE, sizeof(__half))),
      context_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN, sizeof(__half)))
{
    if (!handle_ || !wqkv_fp16_ || !bqkv_fp16_ || !wo_fp16_) {
        throw std::invalid_argument(
            "Invalid fused FP16 AttentionLayer weights");
    }
}

template <typename T>
void AttentionLayer::forward(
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
    run(x, output, tokens, decode,
        device_position, device_cache_length, stream);
}

void AttentionLayer::commit_decode() {
    cache_.commit_append(1);
}

template <typename T>
void AttentionLayer::run(
    const T* x,
    T* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length, // keep this parameter for future batched decode support
    cudaStream_t stream
) {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, __half>);

    if (!x || !output || tokens <= 0) {
        throw std::invalid_argument(
            "Invalid AttentionLayer input");
    }

    if (decode && tokens != 1) {
        throw std::invalid_argument(
            "Attention decode requires exactly one token");
    }
    if ((device_position == nullptr) !=
        (device_cache_length == nullptr)) {
        throw std::invalid_argument(
            "Dynamic Attention requires position and cache length");
    }
    if (device_position && (!decode || tokens != 1)) {
        throw std::invalid_argument(
            "Dynamic Attention requires single-token decode");
    }
    if (!decode && tokens > max_prefill_tokens_) {
        throw std::out_of_range(
            "Prefill chunk exceeds configured capacity");
    }

    const T* wqkv;
    const T* bqkv;
    const T* wo;
    if constexpr (std::is_same_v<T, float>) {
        wqkv = wqkv_;
        bqkv = bqkv_;
        wo = wo_;
    } else {
        wqkv = wqkv_fp16_;
        bqkv = bqkv_fp16_;
        wo = wo_fp16_;
    }

    if (!wqkv || !bqkv || !wo) {
        throw std::invalid_argument(
            "Attention input precision does not match weights");
    }

    const int position = cache_.length();
    if (tokens > cache_.capacity() - position) {
        throw std::out_of_range("Attention cache full");
    }

    T* qkv = qkv_.as<T>();
    T* query;
    T* key;
    T* value;

    model_detail::linear(
        handle_, x, wqkv, qkv,
        tokens, HIDDEN, HIDDEN + 2 * KV_SIZE);
    model_detail::bias_add(
        qkv, bqkv, tokens, HIDDEN + 2 * KV_SIZE, stream);

    if (decode) {
        query = qkv;
        key = query + HIDDEN;
        value = key + KV_SIZE;
    } else {
        model_detail::split_qkv(
            qkv, q_.as<T>(), k_.as<T>(), v_.as<T>(), tokens,
            HIDDEN, KV_SIZE, stream);
        query = q_.as<T>();
        key = k_.as<T>();
        value = v_.as<T>();
    }

    if (device_position) {
        model_detail::apply_rope_dynamic(
            query, rq_.as<T>(), Q_HEADS, HEAD_DIM,
            device_position, stream);
        model_detail::apply_rope_dynamic(
            key, rk_.as<T>(), KV_HEADS, HEAD_DIM,
            device_position, stream);
        cache_.append_decode_graph(
            rk_.as<T>(), value, device_position, stream);
        model_detail::dynamic_decode_attention(
            cache_, rq_.as<T>(), context_.as<T>(),
            Q_HEADS, KV_HEADS, HEAD_DIM,
            device_cache_length, stream);
    } else {
        model_detail::apply_rope(
            query, rq_.as<T>(), tokens,
            Q_HEADS, HEAD_DIM, position, stream);
        model_detail::apply_rope(
            key, rk_.as<T>(), tokens,
            KV_HEADS, HEAD_DIM, position, stream);
        model_detail::append_kv(
            cache_, rk_.as<T>(), value, tokens);
        model_detail::causal_attention(
            cache_, rq_.as<T>(), context_.as<T>(),
            Q_HEADS, KV_HEADS, HEAD_DIM,
            position, tokens, stream);
    }
    model_detail::linear(
        handle_, context_.as<T>(), wo, output,
        tokens, HIDDEN, HIDDEN);
}

void AttentionLayer::reset() {
    cache_.reset();
}

int AttentionLayer::cache_length() const {
    return cache_.length();
}

template void AttentionLayer::forward<float>(
    const float* x,
    float* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream);

template void AttentionLayer::forward<__half>(
    const __half* x,
    __half* output,
    int tokens,
    bool decode,
    const int* device_position,
    const int* device_cache_length,
    cudaStream_t stream);

} // namespace edgeinfer
