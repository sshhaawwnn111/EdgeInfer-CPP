#include "edgeinfer/model/attention_layer.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/kernels/attention.h"
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/kernels/rope.h"
#include "edgeinfer/kernels/transformer_ops.h"

#include <algorithm>
#include <stdexcept>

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

} // namespace

AttentionLayer::AttentionLayer(
    cublasHandle_t handle,
    const float* wq,
    const float* wk,
    const float* wv,
    const float* wo,
    const float* bq,
    const float* bk,
    const float* bv,
    int max_tokens
)
    : AttentionLayer(
          handle, wq, wk, wv, wo, bq, bk, bv,
          max_tokens,
          std::min(max_tokens, DEFAULT_PREFILL_TOKENS))
{}

AttentionLayer::AttentionLayer(
    cublasHandle_t handle,
    const float* wq,
    const float* wk,
    const float* wv,
    const float* wo,
    const float* bq,
    const float* bk,
    const float* bv,
    int max_tokens,
    int max_prefill_tokens
)
    : handle_(handle),
      wq_(wq), wk_(wk), wv_(wv), wo_(wo),
      bq_(bq), bk_(bk), bv_(bv),
      max_prefill_tokens_(
          validate_prefill_tokens(max_tokens, max_prefill_tokens)),
      cache_(max_tokens, KV_HEADS, HEAD_DIM),
      q_(activation_buffer_bytes(max_prefill_tokens_, HIDDEN)),
      k_(activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      v_(activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      rq_(activation_buffer_bytes(max_prefill_tokens_, HIDDEN)),
      rk_(activation_buffer_bytes(max_prefill_tokens_, KV_SIZE)),
      context_(activation_buffer_bytes(max_prefill_tokens_, HIDDEN))
{
    if (!handle_ || !wq_ || !wk_ || !wv_ || !wo_ ||
        !bq_ || !bk_ || !bv_) {
        throw std::invalid_argument(
            "Invalid AttentionLayer arguments");
    }
}

AttentionLayer::AttentionLayer(
    cublasHandle_t handle,
    const __half* wq,
    const __half* wk,
    const __half* wv,
    const __half* wo,
    const __half* bq,
    const __half* bk,
    const __half* bv,
    int max_tokens
)
    : AttentionLayer(
          handle, wq, wk, wv, wo, bq, bk, bv,
          max_tokens,
          std::min(max_tokens, DEFAULT_PREFILL_TOKENS))
{}

AttentionLayer::AttentionLayer(
    cublasHandle_t handle,
    const __half* wq,
    const __half* wk,
    const __half* wv,
    const __half* wo,
    const __half* bq,
    const __half* bk,
    const __half* bv,
    int max_tokens,
    int max_prefill_tokens
)
    : handle_(handle),
      wq_fp16_(wq), wk_fp16_(wk), wv_fp16_(wv), wo_fp16_(wo),
      bq_fp16_(bq), bk_fp16_(bk), bv_fp16_(bv),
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
      rq_(activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN, sizeof(__half))),
      rk_(activation_buffer_bytes(
          max_prefill_tokens_, KV_SIZE, sizeof(__half))),
      context_(activation_buffer_bytes(
          max_prefill_tokens_, HIDDEN, sizeof(__half)))
{
    if (!handle_ || !wq_fp16_ || !wk_fp16_ || !wv_fp16_ ||
        !wo_fp16_ || !bq_fp16_ || !bk_fp16_ || !bv_fp16_) {
        throw std::invalid_argument(
            "Invalid FP16 AttentionLayer arguments");
    }
}

void AttentionLayer::forward(
    const float* x,
    float* output
) {
    if (!x || !output) {
        throw std::invalid_argument("Null tensor");
    }

    if (!wq_) {
        throw std::invalid_argument(
            "FP32 forward used with FP16 AttentionLayer");
    }

    if (cache_.length() >= cache_.capacity()) {
        throw std::out_of_range("Attention cache full");
    }

    const int position = cache_.length();

    linear_fp32(
        handle_, x, wq_, q_.as<float>(),
        1, HIDDEN, HIDDEN);

    linear_fp32(
        handle_, x, wk_, k_.as<float>(),
        1, HIDDEN, KV_SIZE);

    linear_fp32(
        handle_, x, wv_, v_.as<float>(),
        1, HIDDEN, KV_SIZE);

    bias_add_fp32(
        q_.as<float>(), bq_, HIDDEN);

    bias_add_fp32(
        k_.as<float>(), bk_, KV_SIZE);

    bias_add_fp32(
        v_.as<float>(), bv_, KV_SIZE);

    apply_rope(
        q_.as<float>(), rq_.as<float>(),
        Q_HEADS, HEAD_DIM, position);

    apply_rope(
        k_.as<float>(), rk_.as<float>(),
        KV_HEADS, HEAD_DIM, position);

    cache_.append(
        rk_.as<float>(),
        v_.as<float>(),
        1);

    gqa_decode(
        rq_.as<float>(),
        cache_.keys(),
        cache_.values(),
        context_.as<float>(),
        Q_HEADS, KV_HEADS, HEAD_DIM,
        cache_.length());

    linear_fp32(
        handle_, context_.as<float>(), wo_, output,
        1, HIDDEN, HIDDEN);

    // CUDA_CHECK(cudaDeviceSynchronize());
}

void AttentionLayer::forward(
    const __half* x,
    __half* output
) {
    if (!x || !output) {
        throw std::invalid_argument("Null FP16 tensor");
    }

    if (!wq_fp16_) {
        throw std::invalid_argument(
            "FP16 forward used with FP32 AttentionLayer");
    }

    if (cache_.length() >= cache_.capacity()) {
        throw std::out_of_range("Attention cache full");
    }

    const int position = cache_.length();
    linear_fp16(
        handle_, x, wq_fp16_, q_.as<__half>(),
        1, HIDDEN, HIDDEN);
    linear_fp16(
        handle_, x, wk_fp16_, k_.as<__half>(),
        1, HIDDEN, KV_SIZE);
    linear_fp16(
        handle_, x, wv_fp16_, v_.as<__half>(),
        1, HIDDEN, KV_SIZE);

    bias_add_fp16(q_.as<__half>(), bq_fp16_, HIDDEN);
    bias_add_fp16(k_.as<__half>(), bk_fp16_, KV_SIZE);
    bias_add_fp16(v_.as<__half>(), bv_fp16_, KV_SIZE);

    apply_rope_fp16(
        q_.as<__half>(), rq_.as<__half>(),
        Q_HEADS, HEAD_DIM, position);
    apply_rope_fp16(
        k_.as<__half>(), rk_.as<__half>(),
        KV_HEADS, HEAD_DIM, position);

    cache_.append_fp16(
        rk_.as<__half>(), v_.as<__half>(), 1);

    gqa_decode_fp16(
        rq_.as<__half>(),
        cache_.keys_fp16(),
        cache_.values_fp16(),
        context_.as<__half>(),
        Q_HEADS, KV_HEADS, HEAD_DIM,
        cache_.length());

    linear_fp16(
        handle_, context_.as<__half>(), wo_fp16_, output,
        1, HIDDEN, HIDDEN);
}

void AttentionLayer::prefill(
    const float* x,
    float* output,
    int tokens
) {
    if (!x || !output || tokens <= 0) {
        throw std::invalid_argument(
            "Invalid AttentionLayer prefill arguments");
    }

    if (!wq_) {
        throw std::invalid_argument(
            "FP32 prefill used with FP16 AttentionLayer");
    }

    if (tokens > max_prefill_tokens_) {
        throw std::out_of_range(
            "Prefill chunk exceeds configured capacity");
    }

    const int position = cache_.length();
    if (tokens > cache_.capacity() - position) {
        throw std::out_of_range(
            "Attention cache full");
    }

    linear_fp32(
        handle_, x, wq_, q_.as<float>(),
        tokens, HIDDEN, HIDDEN);

    linear_fp32(
        handle_, x, wk_, k_.as<float>(),
        tokens, HIDDEN, KV_SIZE);

    linear_fp32(
        handle_, x, wv_, v_.as<float>(),
        tokens, HIDDEN, KV_SIZE);

    bias_add_batch_fp32(
        q_.as<float>(), bq_, tokens, HIDDEN);

    bias_add_batch_fp32(
        k_.as<float>(), bk_, tokens, KV_SIZE);

    bias_add_batch_fp32(
        v_.as<float>(), bv_, tokens, KV_SIZE);

    apply_rope_batch(
        q_.as<float>(), rq_.as<float>(),
        tokens, Q_HEADS, HEAD_DIM, position);

    apply_rope_batch(
        k_.as<float>(), rk_.as<float>(),
        tokens, KV_HEADS, HEAD_DIM, position);

    cache_.append(
        rk_.as<float>(),
        v_.as<float>(),
        tokens);

    gqa_prefill(
        rq_.as<float>(),
        cache_.keys(),
        cache_.values(),
        context_.as<float>(),
        Q_HEADS,
        KV_HEADS,
        HEAD_DIM,
        position,
        tokens,
        cache_.length());

    linear_fp32(
        handle_, context_.as<float>(), wo_,
        output, tokens, HIDDEN, HIDDEN);

    // CUDA_CHECK(cudaDeviceSynchronize());
}

void AttentionLayer::prefill(
    const __half* x,
    __half* output,
    int tokens
) {
    if (!x || !output || tokens <= 0) {
        throw std::invalid_argument(
            "Invalid FP16 AttentionLayer prefill arguments");
    }

    if (!wq_fp16_) {
        throw std::invalid_argument(
            "FP16 prefill used with FP32 AttentionLayer");
    }

    if (tokens > max_prefill_tokens_) {
        throw std::out_of_range(
            "Prefill chunk exceeds configured capacity");
    }

    const int position = cache_.length();
    if (tokens > cache_.capacity() - position) {
        throw std::out_of_range("Attention cache full");
    }

    linear_fp16(
        handle_, x, wq_fp16_, q_.as<__half>(),
        tokens, HIDDEN, HIDDEN);
    linear_fp16(
        handle_, x, wk_fp16_, k_.as<__half>(),
        tokens, HIDDEN, KV_SIZE);
    linear_fp16(
        handle_, x, wv_fp16_, v_.as<__half>(),
        tokens, HIDDEN, KV_SIZE);

    bias_add_batch_fp16(
        q_.as<__half>(), bq_fp16_, tokens, HIDDEN);
    bias_add_batch_fp16(
        k_.as<__half>(), bk_fp16_, tokens, KV_SIZE);
    bias_add_batch_fp16(
        v_.as<__half>(), bv_fp16_, tokens, KV_SIZE);

    apply_rope_batch_fp16(
        q_.as<__half>(), rq_.as<__half>(),
        tokens, Q_HEADS, HEAD_DIM, position);
    apply_rope_batch_fp16(
        k_.as<__half>(), rk_.as<__half>(),
        tokens, KV_HEADS, HEAD_DIM, position);

    cache_.append_fp16(
        rk_.as<__half>(), v_.as<__half>(), tokens);

    gqa_prefill_fp16(
        rq_.as<__half>(),
        cache_.keys_fp16(),
        cache_.values_fp16(),
        context_.as<__half>(),
        Q_HEADS, KV_HEADS, HEAD_DIM,
        position, tokens, cache_.length());

    linear_fp16(
        handle_, context_.as<__half>(), wo_fp16_, output,
        tokens, HIDDEN, HIDDEN);
}

void AttentionLayer::reset() {
    cache_.reset();
}

int AttentionLayer::cache_length() const {
    return cache_.length();
}

} // namespace edgeinfer
