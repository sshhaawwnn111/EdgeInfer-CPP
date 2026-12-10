
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace edgeinfer {

// Causal GQA attention for a batch of query tokens.
// Q: [query_tokens, q_heads, head_dim]
// KV: [cache_length, kv_heads, head_dim]
// Out: [query_tokens, q_heads, head_dim]
//
// Current implementation limits cache_length <= 128.
// Each query attends through its absolute position:
// query_start + query_index.
void gqa_prefill(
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

// Single-token GQA Decode.
// Q: [q_heads, head_dim]
// KV: [cache_length, kv_heads, head_dim]
// Out: [q_heads, head_dim]
void gqa_decode(
    const float* q,
    const float* cache_k,
    const float* cache_v,
    float* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    int cache_length,
    cudaStream_t stream = nullptr
);

// FP16 storage with FP32 dot-product, softmax, and weighted-sum arithmetic.
void gqa_prefill_fp16(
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

void gqa_decode_fp16(
    const __half* q,
    const __half* cache_k,
    const __half* cache_v,
    __half* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    int cache_length,
    cudaStream_t stream = nullptr
);

}
