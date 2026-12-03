#include "edgeinfer/runtime/kv_cache.h"

#include "edgeinfer/core/cuda_check.h"

#include <limits>
#include <stdexcept>

KVCache::KVCache(
    int capacity,
    int kv_heads,
    int head_dim
)
    : capacity_(capacity),
      kv_heads_(kv_heads),
      head_dim_(head_dim),
      keys_(allocation_bytes(capacity, kv_heads, head_dim)),
      values_(allocation_bytes(capacity, kv_heads, head_dim))
{
    elements_per_token_ =
        static_cast<std::size_t>(kv_heads_) * head_dim_;
}

void KVCache::append(
    const float* device_k,
    const float* device_v,
    int tokens
) {
    if (tokens <= 0 || tokens > capacity_ - length_) {
        throw std::out_of_range(
            "KVCache append exceeds remaining capacity");
    }

    if (!device_k || !device_v) {
        throw std::invalid_argument(
            "KVCache received null input");
    }

    const std::size_t offset =
        static_cast<std::size_t>(length_) * elements_per_token_;
    const std::size_t bytes =
        static_cast<std::size_t>(tokens) *
        elements_per_token_ * sizeof(float);

    float* dst_k = keys_.as<float>() + offset;
    float* dst_v = values_.as<float>() + offset;

    CUDA_CHECK(cudaMemcpy(
        dst_k, device_k, bytes,
        cudaMemcpyDeviceToDevice));

    CUDA_CHECK(cudaMemcpy(
        dst_v, device_v, bytes,
        cudaMemcpyDeviceToDevice));

    length_ += tokens;
}

void KVCache::reset() {
    CUDA_CHECK(cudaDeviceSynchronize());
    length_ = 0;
}

int KVCache::length() const {
    return length_;
}

int KVCache::capacity() const {
    return capacity_;
}

int KVCache::kv_heads() const {
    return kv_heads_;
}

int KVCache::head_dim() const {
    return head_dim_;
}

const float* KVCache::keys() const {
    return keys_.as<float>();
}

const float* KVCache::values() const {
    return values_.as<float>();
}

std::size_t KVCache::allocation_bytes(
    int capacity,
    int heads,
    int dim
) {
    if (capacity <= 0 || heads <= 0 || dim <= 0) {
        throw std::invalid_argument(
            "Invalid KVCache dimensions");
    }

    const std::size_t c = static_cast<std::size_t>(capacity);
    const std::size_t h = static_cast<std::size_t>(heads);
    const std::size_t d = static_cast<std::size_t>(dim);
    const std::size_t max =
        std::numeric_limits<std::size_t>::max();

    if (c > max / h ||
        c * h > max / d ||
        c * h * d > max / sizeof(float)) {
        throw std::overflow_error(
            "KVCache allocation size overflow");
    }

    return c * h * d * sizeof(float);
}
