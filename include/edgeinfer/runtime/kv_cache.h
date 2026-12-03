
#pragma once

#include "edgeinfer/core/cuda_buffer.h"

#include <cstddef>

class KVCache {
public:
    KVCache(int capacity, int kv_heads, int head_dim);

    // Input must already reside in GPU memory.
    // Layout: [tokens, kv_heads, head_dim]
    void append(
        const float* device_k,
        const float* device_v,
        int tokens
    );

    // Logical reset, no memory allocation or clearing.
    void reset();

    int length() const;
    int capacity() const;
    int kv_heads() const;
    int head_dim() const;

    const float* keys() const;

    const float* values() const;

private:
    static std::size_t allocation_bytes(
        int capacity, int heads, int dim);

    int capacity_;
    int kv_heads_;
    int head_dim_;
    int length_ = 0;
    std::size_t elements_per_token_ = 0;

    CudaBuffer keys_;
    CudaBuffer values_;
};
