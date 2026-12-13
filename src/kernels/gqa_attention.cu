
#include "edgeinfer/kernels/attention.h"
#include "edgeinfer/core/cuda_check.h"

#include <cmath>
#include <stdexcept>

namespace edgeinfer {

constexpr int MAX_CONTEXT = 128;

template <typename T>
__device__ __forceinline__ float to_float(T value) {
    return static_cast<float>(value);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half value) {
    return __half2float(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value) {
    return static_cast<T>(value);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float value) {
    return __float2half_rn(value);
}

// One block processes one query head.
// Each thread handles one dimension.
template <typename T>
__global__ void gqa_kernel(
    const T* q,
    const T* k,
    const T* v,
    T* output,
    int kv_heads,
    int head_dim,
    int group_size,
    int query_start,
    const int* dynamic_cache_length,
    const int* dynamic_query_start
) {
    int head = blockIdx.x;
    int query_index = blockIdx.y;
    int d = threadIdx.x;
    int kv_head = head / group_size;
    int start = dynamic_query_start
        ? *dynamic_query_start : query_start;
    int query_position = start + query_index;
    int length = dynamic_cache_length
        ? *dynamic_cache_length : query_position + 1;

    // extern keyword is used to declare a dynamic shared memory array. 
    // The size of this dynamic memory space is determined at kernel launch time by the third argument.
    extern __shared__ float reduction[]; // cross product ready for reduction.
    __shared__ float scores[MAX_CONTEXT]; // scores for each token t.
    __shared__ float denom; // denominator for softmax normalization.

    const T* query =
        q + (query_index * gridDim.x + head) * head_dim;


    // Compute K^T * Q for each token t, then reduce the result to get the score for each token t.
    for (int t = 0; t < length; ++t) {
        int offset = (t * kv_heads + kv_head)
                     * head_dim;

        reduction[d] =
            to_float(query[d]) * to_float(k[offset + d]);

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
                  to_float(v[offset + d]);
    }

    output[(query_index * gridDim.x + head) * head_dim + d] =
        from_float<T>(result);
}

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
    gqa_kernel<float><<<grid, head_dim,
                        shared_bytes, stream>>>(
        q, cache_k, cache_v, output,
        kv_heads, head_dim,
        group, query_start, nullptr, nullptr);

    CUDA_CHECK(cudaGetLastError());
}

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
    gqa_kernel<__half><<<grid, head_dim, shared_bytes, stream>>>(
        q, cache_k, cache_v, output,
        kv_heads, head_dim, group, query_start,
        nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_decode_dynamic(
    const float* q,
    const float* cache_k,
    const float* cache_v,
    float* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* cache_length,
    cudaStream_t stream
) {
    if (!q || !cache_k || !cache_v || !output || !cache_length ||
        q_heads <= 0 || kv_heads <= 0 ||
        q_heads % kv_heads != 0 ||
        head_dim <= 0 || head_dim > 1024 ||
        (head_dim & (head_dim - 1)) != 0) {
        throw std::invalid_argument(
            "Invalid dynamic GQA arguments");
    }

    const int group = q_heads / kv_heads;
    dim3 grid(q_heads, 1);
    gqa_kernel<float><<<grid, head_dim,
        head_dim * sizeof(float), stream>>>(
            q, cache_k, cache_v, output,
            kv_heads, head_dim, group, 0,
            cache_length, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_decode_dynamic_fp16(
    const __half* q,
    const __half* cache_k,
    const __half* cache_v,
    __half* output,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* cache_length,
    cudaStream_t stream
) {
    if (!q || !cache_k || !cache_v || !output || !cache_length ||
        q_heads <= 0 || kv_heads <= 0 ||
        q_heads % kv_heads != 0 ||
        head_dim <= 0 || head_dim > 1024 ||
        (head_dim & (head_dim - 1)) != 0) {
        throw std::invalid_argument(
            "Invalid dynamic FP16 GQA arguments");
    }

    const int group = q_heads / kv_heads;
    dim3 grid(q_heads, 1);
    gqa_kernel<__half><<<grid, head_dim,
        head_dim * sizeof(float), stream>>>(
            q, cache_k, cache_v, output,
            kv_heads, head_dim, group, 0,
            cache_length, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

}
