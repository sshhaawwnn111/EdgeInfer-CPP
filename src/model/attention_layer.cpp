#include "edgeinfer/model/attention_layer.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/kernels/attention.h"
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/kernels/rope.h"
#include "edgeinfer/kernels/transformer_ops.h"

#include <stdexcept>

namespace edgeinfer {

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
    : handle_(handle),
      wq_(wq), wk_(wk), wv_(wv), wo_(wo),
      bq_(bq), bk_(bk), bv_(bv),
      cache_(max_tokens, KV_HEADS, HEAD_DIM),
      q_(HIDDEN * sizeof(float)),
      k_(KV_SIZE * sizeof(float)),
      v_(KV_SIZE * sizeof(float)),
      rq_(HIDDEN * sizeof(float)),
      rk_(KV_SIZE * sizeof(float)),
      context_(HIDDEN * sizeof(float))
{
    if (!handle_ || !wq_ || !wk_ || !wv_ || !wo_ ||
        !bq_ || !bk_ || !bv_) {
        throw std::invalid_argument(
            "Invalid AttentionLayer arguments");
    }

    if (max_tokens < 1 || max_tokens > 128) {
        throw std::invalid_argument(
            "Current GQA supports 1..128 tokens");
    }
}

void AttentionLayer::forward(
    const float* x,
    float* output
) {
    if (!x || !output) {
        throw std::invalid_argument("Null tensor");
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

    CUDA_CHECK(cudaDeviceSynchronize());
}

void AttentionLayer::reset() {
    cache_.reset();
}

int AttentionLayer::cache_length() const {
    return cache_.length();
}

} // namespace edgeinfer
