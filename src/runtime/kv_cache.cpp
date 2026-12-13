#include "edgeinfer/runtime/kv_cache.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/kernels/transformer_ops.h"

#include <limits>
#include <stdexcept>

KVCache::KVCache(
    int capacity,
    int kv_heads,
    int head_dim,
    KVCacheStorageType storage_type
)
    : capacity_(capacity),
      kv_heads_(kv_heads),
      head_dim_(head_dim),
      storage_type_(storage_type),
      keys_(allocation_bytes(
          capacity, kv_heads, head_dim, storage_type)),
      values_(allocation_bytes(
          capacity, kv_heads, head_dim, storage_type))
{
    elements_per_token_ =
        static_cast<std::size_t>(kv_heads_) * head_dim_;
}

void KVCache::append(
    const float* device_k,
    const float* device_v,
    int tokens
) {
    if (storage_type_ != KVCacheStorageType::FP32) {
        throw std::invalid_argument(
            "FP32 append used with non-FP32 KVCache");
    }

    append_bytes(
        device_k, device_v, tokens, sizeof(float));
}

void KVCache::append_fp16(
    const __half* device_k,
    const __half* device_v,
    int tokens
) {
    if (storage_type_ != KVCacheStorageType::FP16) {
        throw std::invalid_argument(
            "FP16 append used with non-FP16 KVCache");
    }

    append_bytes(
        device_k, device_v, tokens, sizeof(__half));
}

void KVCache::append_decode_graph(
    const float* device_k,
    const float* device_v,
    const int* device_position,
    cudaStream_t stream
) {
    if (storage_type_ != KVCacheStorageType::FP32) {
        throw std::invalid_argument(
            "FP32 graph append used with non-FP32 KVCache");
    }
    if (!device_k || !device_v || !device_position ||
        length_ >= capacity_) {
        throw std::out_of_range(
            "Invalid FP32 graph KV-cache append");
    }

    edgeinfer::append_kv_cache_fp32(
        device_k, device_v,
        keys_.as<float>(), values_.as<float>(),
        device_position,
        static_cast<int>(elements_per_token_), stream);
}

void KVCache::append_decode_graph(
    const __half* device_k,
    const __half* device_v,
    const int* device_position,
    cudaStream_t stream
) {
    if (storage_type_ != KVCacheStorageType::FP16) {
        throw std::invalid_argument(
            "FP16 graph append used with non-FP16 KVCache");
    }
    if (!device_k || !device_v || !device_position ||
        length_ >= capacity_) {
        throw std::out_of_range(
            "Invalid FP16 graph KV-cache append");
    }

    edgeinfer::append_kv_cache_fp16(
        device_k, device_v,
        keys_.as<__half>(), values_.as<__half>(),
        device_position,
        static_cast<int>(elements_per_token_), stream);
}

void KVCache::commit_append(int tokens) {
    if (tokens <= 0 || tokens > capacity_ - length_) {
        throw std::out_of_range(
            "KVCache commit exceeds remaining capacity");
    }
    length_ += tokens;
}

void KVCache::append_bytes(
    const void* device_k,
    const void* device_v,
    int tokens,
    std::size_t element_size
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
        elements_per_token_ * element_size;

    auto* dst_k = static_cast<unsigned char*>(
        keys_.data()) + offset * element_size;
    auto* dst_v = static_cast<unsigned char*>(
        values_.data()) + offset * element_size;

    CUDA_CHECK(cudaMemcpy(
        dst_k, device_k, bytes,
        cudaMemcpyDeviceToDevice));

    CUDA_CHECK(cudaMemcpy(
        dst_v, device_v, bytes,
        cudaMemcpyDeviceToDevice));

    commit_append(tokens);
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
    if (storage_type_ != KVCacheStorageType::FP32) {
        throw std::logic_error(
            "FP32 key access used with non-FP32 KVCache");
    }
    return keys_.as<float>();
}

const float* KVCache::values() const {
    if (storage_type_ != KVCacheStorageType::FP32) {
        throw std::logic_error(
            "FP32 value access used with non-FP32 KVCache");
    }
    return values_.as<float>();
}

const __half* KVCache::keys_fp16() const {
    if (storage_type_ != KVCacheStorageType::FP16) {
        throw std::logic_error(
            "FP16 key access used with non-FP16 KVCache");
    }
    return keys_.as<__half>();
}

const __half* KVCache::values_fp16() const {
    if (storage_type_ != KVCacheStorageType::FP16) {
        throw std::logic_error(
            "FP16 value access used with non-FP16 KVCache");
    }
    return values_.as<__half>();
}

KVCacheStorageType KVCache::storage_type() const {
    return storage_type_;
}

std::size_t KVCache::allocation_bytes(
    int capacity,
    int heads,
    int dim,
    KVCacheStorageType storage_type
) {
    if (capacity <= 0 || heads <= 0 || dim <= 0) {
        throw std::invalid_argument(
            "Invalid KVCache dimensions");
    }

    const std::size_t c = static_cast<std::size_t>(capacity);
    const std::size_t h = static_cast<std::size_t>(heads);
    const std::size_t d = static_cast<std::size_t>(dim);
    std::size_t element_size = 0;
    switch (storage_type) {
        case KVCacheStorageType::FP32:
            element_size = sizeof(float);
            break;
        case KVCacheStorageType::FP16:
            element_size = sizeof(__half);
            break;
        default:
            throw std::invalid_argument(
                "Invalid KVCache storage type");
    }
    const std::size_t max =
        std::numeric_limits<std::size_t>::max();

    if (c > max / h ||
        c * h > max / d ||
        c * h * d > max / element_size) {
        throw std::overflow_error(
            "KVCache allocation size overflow");
    }

    return c * h * d * element_size;
}
