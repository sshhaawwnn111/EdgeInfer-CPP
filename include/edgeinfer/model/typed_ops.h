#pragma once

#include "edgeinfer/kernels/attention.h"
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/kernels/rope.h"
#include "edgeinfer/kernels/transformer_ops.h"
#include "edgeinfer/runtime/kv_cache.h"

#include <cstddef>
#include <type_traits>

namespace edgeinfer::model_detail {

template <typename T>
inline constexpr bool is_supported_element_v =
    std::is_same_v<T, float> || std::is_same_v<T, __half>;

inline std::size_t activation_buffer_bytes(
    int tokens,
    int features,
    std::size_t element_size = sizeof(float)
) {
    return static_cast<std::size_t>(tokens) *
           static_cast<std::size_t>(features) * element_size;
}

template <typename T>
void linear(
    cublasHandle_t handle,
    const T* x,
    const T* weights,
    T* output,
    int tokens,
    int input_features,
    int output_features
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        linear_fp32(
            handle, x, weights, output,
            tokens, input_features, output_features);
    } else {
        linear_fp16(
            handle, x, weights, output,
            tokens, input_features, output_features);
    }
}

template <typename T>
void rmsnorm(
    const T* x,
    const T* gamma,
    T* output,
    int tokens,
    int features,
    cudaStream_t stream = nullptr
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        rmsnorm_fp32(
            x, gamma, output, tokens, features, 1e-6f, stream);
    } else {
        rmsnorm_fp16(
            x, gamma, output, tokens, features, 1e-6f, stream);
    }
}

template <typename T>
void bias_add(
    T* x,
    const T* bias,
    int tokens,
    int features,
    cudaStream_t stream = nullptr
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        bias_add_fp32(x, bias, tokens, features, stream);
    } else {
        bias_add_fp16(x, bias, tokens, features, stream);
    }
}

template <typename T>
void residual_add(
    const T* x,
    const T* residual,
    T* output,
    int elements,
    cudaStream_t stream = nullptr
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        residual_add_fp32(x, residual, output, elements, stream);
    } else {
        residual_add_fp16(x, residual, output, elements, stream);
    }
}

template <typename T>
void silu_mul_interleaved(
    const T* gate_up,
    T* output,
    int tokens,
    int features,
    cudaStream_t stream = nullptr
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        silu_mul_interleaved_fp32(
            gate_up, output, tokens, features, stream);
    } else {
        silu_mul_interleaved_fp16(
            gate_up, output, tokens, features, stream);
    }
}

template <typename T>
void apply_rope(
    const T* input,
    T* output,
    int tokens,
    int heads,
    int head_dim,
    int position,
    cudaStream_t stream = nullptr
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        edgeinfer::apply_rope(
            input, output, tokens, heads, head_dim, position,
            1000000.0f, stream);
    } else {
        apply_rope_fp16(
            input, output, tokens, heads, head_dim, position,
            1000000.0f, stream);
    }
}

template <typename T>
void apply_rope_dynamic(
    const T* input,
    T* output,
    int heads,
    int head_dim,
    const int* position,
    cudaStream_t stream
) {
    static_assert(is_supported_element_v<T>);
    edgeinfer::apply_rope_dynamic(
        input, output, heads, head_dim, position, stream);
}

template <typename T>
void split_qkv(
    const T* qkv,
    T* q,
    T* k,
    T* v,
    int tokens,
    int q_features,
    int kv_features,
    cudaStream_t stream = nullptr
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        split_qkv_fp32(
            qkv, q, k, v, tokens, q_features, kv_features, stream);
    } else {
        split_qkv_fp16(
            qkv, q, k, v, tokens, q_features, kv_features, stream);
    }
}

template <typename T>
void append_kv(
    KVCache& cache,
    const T* keys,
    const T* values,
    int tokens
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        cache.append(keys, values, tokens);
    } else {
        cache.append_fp16(keys, values, tokens);
    }
}

template <typename T>
void causal_attention(
    KVCache& cache,
    const T* query,
    T* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    int position,
    int tokens,
    cudaStream_t stream = nullptr
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        gqa_causal(
            query, cache.keys(), cache.values(), output,
            q_heads, kv_heads, head_dim, position, tokens,
            cache.length(), stream);
    } else {
        gqa_causal_fp16(
            query, cache.keys_fp16(), cache.values_fp16(), output,
            q_heads, kv_heads, head_dim, position, tokens,
            cache.length(), stream);
    }
}

template <typename T>
void dynamic_decode_attention(
    KVCache& cache,
    const T* query,
    T* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* device_cache_length,
    cudaStream_t stream
) {
    static_assert(is_supported_element_v<T>);
    if constexpr (std::is_same_v<T, float>) {
        gqa_decode_dynamic(
            query, cache.keys(), cache.values(), output,
            q_heads, kv_heads, head_dim,
            device_cache_length, stream);
    } else {
        gqa_decode_dynamic_fp16(
            query, cache.keys_fp16(), cache.values_fp16(), output,
            q_heads, kv_heads, head_dim,
            device_cache_length, stream);
    }
}

} // namespace edgeinfer::model_detail
