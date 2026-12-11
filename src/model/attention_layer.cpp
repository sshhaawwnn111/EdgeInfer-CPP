#include "edgeinfer/model/attention_layer.h"

#include "edgeinfer/kernels/attention.h"
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/kernels/rope.h"
#include "edgeinfer/kernels/transformer_ops.h"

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

std::size_t activation_buffer_bytes(
    int tokens,
    int features,
    std::size_t element_size = sizeof(float)
) {
    return static_cast<std::size_t>(tokens) *
           static_cast<std::size_t>(features) * element_size;
}

void linear(
    cublasHandle_t handle,
    const float* x, const float* weights, float* output,
    int tokens, int input_features, int output_features
) {
    linear_fp32(
        handle, x, weights, output,
        tokens, input_features, output_features);
}

void linear(
    cublasHandle_t handle,
    const __half* x, const __half* weights, __half* output,
    int tokens, int input_features, int output_features
) {
    linear_fp16(
        handle, x, weights, output,
        tokens, input_features, output_features);
}

void add_bias(
    float* x, const float* bias, int tokens, int features
) {
    bias_add_fp32(x, bias, tokens, features);
}

void add_bias(
    __half* x, const __half* bias, int tokens, int features
) {
    bias_add_fp16(x, bias, tokens, features);
}

void run_rope(
    const float* input, float* output,
    int tokens, int heads, int head_dim, int position
) {
    edgeinfer::apply_rope(
        input, output, tokens, heads, head_dim, position);
}

void run_rope(
    const __half* input, __half* output,
    int tokens, int heads, int head_dim, int position
) {
    apply_rope_fp16(
        input, output, tokens, heads, head_dim, position);
}

void split_qkv(
    const float* qkv, float* q, float* k, float* v,
    int tokens
) {
    split_qkv_fp32(qkv, q, k, v, tokens, AttentionLayer::HIDDEN,
                   AttentionLayer::KV_SIZE);
}

void split_qkv(
    const __half* qkv, __half* q, __half* k, __half* v,
    int tokens
) {
    split_qkv_fp16(qkv, q, k, v, tokens, AttentionLayer::HIDDEN,
                   AttentionLayer::KV_SIZE);
}

void append_kv(
    KVCache& cache,
    const float* keys, const float* values, int tokens
) {
    cache.append(keys, values, tokens);
}

void append_kv(
    KVCache& cache,
    const __half* keys, const __half* values, int tokens
) {
    cache.append_fp16(keys, values, tokens);
}

void compute_attention(
    KVCache& cache,
    const float* query, float* output,
    int position, int tokens, bool decode
) {
    if (decode) {
        gqa_decode(
            query, cache.keys(), cache.values(), output,
            AttentionLayer::Q_HEADS, AttentionLayer::KV_HEADS,
            AttentionLayer::HEAD_DIM, cache.length());
    } else {
        gqa_prefill(
            query, cache.keys(), cache.values(), output,
            AttentionLayer::Q_HEADS, AttentionLayer::KV_HEADS,
            AttentionLayer::HEAD_DIM, position, tokens,
            cache.length());
    }
}

void compute_attention(
    KVCache& cache,
    const __half* query, __half* output,
    int position, int tokens, bool decode
) {
    if (decode) {
        gqa_decode_fp16(
            query, cache.keys_fp16(), cache.values_fp16(), output,
            AttentionLayer::Q_HEADS, AttentionLayer::KV_HEADS,
            AttentionLayer::HEAD_DIM, cache.length());
    } else {
        gqa_prefill_fp16(
            query, cache.keys_fp16(), cache.values_fp16(), output,
            AttentionLayer::Q_HEADS, AttentionLayer::KV_HEADS,
            AttentionLayer::HEAD_DIM, position, tokens,
            cache.length());
    }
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
      q_(activation_buffer_bytes(max_prefill_tokens_, HIDDEN)),
      k_(activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      v_(activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      qkv_(activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN + 2 * KV_SIZE)),
      rq_(activation_buffer_bytes(max_prefill_tokens_, HIDDEN)),
      rk_(activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      context_(activation_buffer_bytes(max_prefill_tokens_, HIDDEN))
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
      q_(activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN, sizeof(__half))),
      k_(activation_buffer_bytes(
          max_prefill_tokens_, KV_SIZE, sizeof(__half))),
      v_(activation_buffer_bytes(
          max_prefill_tokens_, KV_SIZE, sizeof(__half))),
      qkv_(activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN + 2 * KV_SIZE,
          sizeof(__half))),
      rq_(activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN, sizeof(__half))),
      rk_(activation_buffer_bytes(
          max_prefill_tokens_, KV_SIZE, sizeof(__half))),
      context_(activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN, sizeof(__half)))
{
    if (!handle_ || !wqkv_fp16_ || !bqkv_fp16_ || !wo_fp16_) {
        throw std::invalid_argument(
            "Invalid fused FP16 AttentionLayer weights");
    }
}

void AttentionLayer::forward(
    const float* x,
    float* output,
    int tokens,
    bool decode
) {
    run(x, output, tokens, decode);
}

void AttentionLayer::forward(
    const __half* x,
    __half* output,
    int tokens,
    bool decode
) {
    run(x, output, tokens, decode);
}

template <typename T>
void AttentionLayer::run(
    const T* x,
    T* output,
    int tokens,
    bool decode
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

    linear(handle_, x, wqkv, qkv,
           tokens, HIDDEN, HIDDEN + 2 * KV_SIZE);
    add_bias(qkv, bqkv, tokens, HIDDEN + 2 * KV_SIZE);

    if (decode) {
        query = qkv;
        key = query + HIDDEN;
        value = key + KV_SIZE;
    } else {
        split_qkv(
            qkv, q_.as<T>(), k_.as<T>(), v_.as<T>(), tokens);
        query = q_.as<T>();
        key = k_.as<T>();
        value = v_.as<T>();
    }

    run_rope(
        query, rq_.as<T>(), tokens, Q_HEADS, HEAD_DIM, position);
    run_rope(
        key, rk_.as<T>(), tokens, KV_HEADS, HEAD_DIM, position);
    append_kv(cache_, rk_.as<T>(), value, tokens);
    compute_attention(
        cache_, rq_.as<T>(), context_.as<T>(),
        position, tokens, decode);
    linear(
        handle_, context_.as<T>(), wo, output,
        tokens, HIDDEN, HIDDEN);
}

void AttentionLayer::reset() {
    cache_.reset();
}

int AttentionLayer::cache_length() const {
    return cache_.length();
}

} // namespace edgeinfer
