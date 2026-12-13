
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace edgeinfer {

// Causal GQA attention for a batch of query tokens, including one-token decode.
// Q: [query_tokens, q_heads, head_dim]
// KV: [cache_length, kv_heads, head_dim]
// Out: [query_tokens, q_heads, head_dim]
//
// Current implementation limits cache_length <= 128.
// Each query attends through its absolute position:
// query_start + query_index.
void gqa_causal(
    const float* q,
    const float* cache_k,
    const float* cache_v,
    float* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    int query_start,
    int query_tokens,
    int cache_length,
    cudaStream_t stream = nullptr
);

// FP16 storage with FP32 dot-product, softmax, and weighted-sum arithmetic.
void gqa_causal_fp16(
    const __half* q,
    const __half* cache_k,
    const __half* cache_v,
    __half* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    int query_start,
    int query_tokens,
    int cache_length,
    cudaStream_t stream = nullptr
);

void gqa_decode_dynamic(
    const float* q,
    const float* cache_k,
    const float* cache_v,
    float* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* cache_length,
    cudaStream_t stream = nullptr
);

void gqa_decode_dynamic_fp16(
    const __half* q,
    const __half* cache_k,
    const __half* cache_v,
    __half* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* cache_length,
    cudaStream_t stream = nullptr
);

}
