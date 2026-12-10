
#include "edgeinfer/kernels/attention.h"
#include "edgeinfer/core/cuda_check.h"

#include <cmath>
#include <stdexcept>

namespace edgeinfer {

constexpr int MAX_CONTEXT = 128;

// One block processes one query head.
// Each thread handles one dimension.
__global__ void gqa_kernel(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    int kv_heads,
    int head_dim,
    int group_size,
    int query_start
) {
    int head = blockIdx.x;
    int query_index = blockIdx.y;
    int d = threadIdx.x;
    int kv_head = head / group_size;
    int query_position = query_start + query_index;
    int length = query_position + 1;

    // extern keyword is used to declare a dynamic shared memory array. 
    // The size of this dynamic memory space is determined at kernel launch time by the third argument.
    extern __shared__ float reduction[]; // cross product ready for reduction.
    __shared__ float scores[MAX_CONTEXT]; // scores for each token t.
    __shared__ float denom; // denominator for softmax normalization.

    const float* query =
        q + (query_index * gridDim.x + head) * head_dim;


    // Compute K^T * Q for each token t, then reduce the result to get the score for each token t.
    for (int t = 0; t < length; ++t) {
        int offset = (t * kv_heads + kv_head)
                     * head_dim;

        reduction[d] =
            query[d] * k[offset + d];

        __syncthreads();

        for (int stride = head_dim / 2;
             stride > 0; stride >>= 1) {
            if (d < stride) {
                reduction[d] +=
                    reduction[d + stride];
            }
            __syncthreads();
        }

        if (d == 0) {
            scores[t] = reduction[0] /
                        sqrtf(float(head_dim));
        }
        __syncthreads();
    }

    if (d == 0) {
        float maximum = -INFINITY;

        for (int t = 0; t < length; ++t) {
            maximum = fmaxf(maximum, scores[t]);
        }

        float sum = 0.0f;

        for (int t = 0; t < length; ++t) {
            // Subtract the maximum from each score to prevent overflow in the exponential function.
            scores[t] = expf(scores[t] - maximum);
            sum += scores[t];
        }

        denom = sum;
    }

    __syncthreads();

    float result = 0.0f;

    for (int t = 0; t < length; ++t) {
        int offset = (t * kv_heads + kv_head)
                     * head_dim;

        result += (scores[t] / denom) *
                  v[offset + d];
    }

    output[(query_index * gridDim.x + head) * head_dim + d] =
        result;
}

__global__ void gqa_fp16_kernel(
    const __half* q,
    const __half* k,
    const __half* v,
    __half* output,
    int kv_heads,
    int head_dim,
    int group_size,
    int query_start
) {
    int head = blockIdx.x;
    int query_index = blockIdx.y;
    int d = threadIdx.x;
    int kv_head = head / group_size;
    int query_position = query_start + query_index;
    int length = query_position + 1;

    extern __shared__ float reduction[];
    __shared__ float scores[MAX_CONTEXT];
    __shared__ float denom;

    const __half* query =
        q + (query_index * gridDim.x + head) * head_dim;

    for (int t = 0; t < length; ++t) {
        int offset = (t * kv_heads + kv_head) * head_dim;
        float query_value = __half2float(query[d]);
        float key_value = __half2float(k[offset + d]);
        reduction[d] = query_value * key_value;

        __syncthreads();

        for (int stride = head_dim / 2;
             stride > 0; stride >>= 1) {
            if (d < stride) {
                reduction[d] += reduction[d + stride];
            }
            __syncthreads();
        }

        if (d == 0) {
            scores[t] = reduction[0] /
                        sqrtf(static_cast<float>(head_dim));
        }
        __syncthreads();
    }

    if (d == 0) {
        float maximum = -INFINITY;
        for (int t = 0; t < length; ++t) {
            maximum = fmaxf(maximum, scores[t]);
        }

        float sum = 0.0f;
        for (int t = 0; t < length; ++t) {
            scores[t] = expf(scores[t] - maximum);
            sum += scores[t];
        }
        denom = sum;
    }

    __syncthreads();

    float result = 0.0f;
    for (int t = 0; t < length; ++t) {
        int offset = (t * kv_heads + kv_head) * head_dim;
        float value = __half2float(v[offset + d]);
        result += (scores[t] / denom) * value;
    }

    output[(query_index * gridDim.x + head) * head_dim + d] =
        __float2half_rn(result);
}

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
    cudaStream_t stream
) {
    if (!q || !cache_k || !cache_v || !output ||
        q_heads <= 0 ||
        kv_heads <= 0 ||
        q_heads % kv_heads != 0 ||
        head_dim <= 0 ||
        head_dim > 1024 ||
        (head_dim & (head_dim - 1)) != 0 ||
        query_start < 0 ||
        query_tokens <= 0 ||
        cache_length < 1 ||
        cache_length > MAX_CONTEXT ||
        query_start > cache_length ||
        query_tokens > cache_length - query_start) {
        throw std::invalid_argument(
            "Invalid GQA arguments");
    }

    int group = q_heads / kv_heads;
    size_t shared_bytes =
        head_dim * sizeof(float);

    dim3 grid(q_heads, query_tokens);
    gqa_kernel<<<grid, head_dim,
                 shared_bytes, stream>>>(
        q, cache_k, cache_v, output,
        kv_heads, head_dim,
        group, query_start);

    CUDA_CHECK(cudaGetLastError());
}

void gqa_decode(
    const float* q,
    const float* cache_k,
    const float* cache_v,
    float* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    int cache_length,
    cudaStream_t stream
) {
    if (cache_length < 1) {
        throw std::invalid_argument(
            "Invalid GQA arguments");
    }

    gqa_prefill(
        q, cache_k, cache_v, output,
        q_heads, kv_heads, head_dim,
        cache_length - 1, 1, cache_length, stream);
}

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
    cudaStream_t stream
) {
    if (!q || !cache_k || !cache_v || !output ||
        q_heads <= 0 ||
        kv_heads <= 0 ||
        q_heads % kv_heads != 0 ||
        head_dim <= 0 ||
        head_dim > 1024 ||
        (head_dim & (head_dim - 1)) != 0 ||
        query_start < 0 ||
        query_tokens <= 0 ||
        cache_length < 1 ||
        cache_length > MAX_CONTEXT ||
        query_start > cache_length ||
        query_tokens > cache_length - query_start) {
        throw std::invalid_argument(
            "Invalid FP16 GQA arguments");
    }

    int group = q_heads / kv_heads;
    size_t shared_bytes = head_dim * sizeof(float);
    dim3 grid(q_heads, query_tokens);
    gqa_fp16_kernel<<<grid, head_dim, shared_bytes, stream>>>(
        q, cache_k, cache_v, output,
        kv_heads, head_dim, group, query_start);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_decode_fp16(
    const __half* q,
    const __half* cache_k,
    const __half* cache_v,
    __half* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    int cache_length,
    cudaStream_t stream
) {
    if (cache_length < 1) {
        throw std::invalid_argument(
            "Invalid FP16 GQA arguments");
    }

    gqa_prefill_fp16(
        q, cache_k, cache_v, output,
        q_heads, kv_heads, head_dim,
        cache_length - 1, 1, cache_length, stream);
}

}
