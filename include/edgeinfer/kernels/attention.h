
#pragma once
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

}
