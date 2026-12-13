
#pragma once

#include "edgeinfer/core/cuda_buffer.h"

#include <cuda_fp16.h>

#include <cstddef>

enum class KVCacheStorageType {
    FP32,
    FP16
};

class KVCache {
public:
    KVCache(
        int capacity,
        int kv_heads,
        int head_dim,
        KVCacheStorageType storage_type = KVCacheStorageType::FP32);

    // Input must already reside in GPU memory.
    // Layout: [tokens, kv_heads, head_dim]
    void append(
        const float* device_k,
        const float* device_v,
        int tokens
    );

    void append_fp16(
        const __half* device_k,
        const __half* device_v,
        int tokens
    );

    void append_decode_graph(
        const float* device_k,
        const float* device_v,
        const int* device_position,
        cudaStream_t stream = nullptr);

    void append_decode_graph(
        const __half* device_k,
        const __half* device_v,
        const int* device_position,
        cudaStream_t stream = nullptr);

    void commit_append(int tokens);

    // Logical reset, no memory allocation or clearing.
    void reset();

    int length() const;
    int capacity() const;
    int kv_heads() const;
    int head_dim() const;

    const float* keys() const;

    const float* values() const;

    const __half* keys_fp16() const;

    const __half* values_fp16() const;

    KVCacheStorageType storage_type() const;

private:
    static std::size_t allocation_bytes(
        int capacity, int heads, int dim,
        KVCacheStorageType storage_type);

    void append_bytes(
        const void* device_k,
        const void* device_v,
        int tokens,
        std::size_t element_size);

    int capacity_;
    int kv_heads_;
    int head_dim_;
    KVCacheStorageType storage_type_;
    int length_ = 0;
    std::size_t elements_per_token_ = 0;

    CudaBuffer keys_;
    CudaBuffer values_;
};
