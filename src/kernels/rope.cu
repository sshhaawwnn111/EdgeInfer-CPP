
#include "edgeinfer/kernels/rope.h"
#include "edgeinfer/core/cuda_check.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace edgeinfer {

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

template <typename T>
__global__ void rope_kernel(
    const T* input,
    T* output,
    int head_dim,
    int position,
    float theta_base
) {
    int head = blockIdx.x;
    int j = blockIdx.y * blockDim.x + threadIdx.x;
    int half = head_dim / 2;

    if (j >= half) return;

    int offset = head * head_dim;

    float angle = static_cast<float>(position) *
        powf(theta_base, -2.0f * j / head_dim);

    float s, c;
    sincosf(angle, &s, &c);

    float a = to_float(input[offset + j]);
    float b = to_float(input[offset + j + half]);

    output[offset + j] = from_float<T>(a * c - b * s);
    output[offset + j + half] =
        from_float<T>(b * c + a * s);
}

template <typename T>
__global__ void rope_batch_kernel(
    const T* input,
    T* output,
    int heads,
    int head_dim,
    int position_start,
    float theta_base
) {
    int head = blockIdx.x;
    int token = blockIdx.y;
    int j = blockIdx.z * blockDim.x + threadIdx.x;
    int half = head_dim / 2;

    if (j >= half) return;

    int offset = (token * heads + head) * head_dim;
    int position = position_start + token;
    float angle = static_cast<float>(position) *
        powf(theta_base, -2.0f * j / head_dim);

    float s, c;
    sincosf(angle, &s, &c);

    float a = to_float(input[offset + j]);
    float b = to_float(input[offset + j + half]);

    output[offset + j] = from_float<T>(a * c - b * s);
    output[offset + j + half] =
        from_float<T>(b * c + a * s);
}

void apply_rope(
    const float* input,
    float* output,
    int heads,
    int head_dim,
    int position,
    float theta_base,
    cudaStream_t stream
) {
    if (!input || !output ||
        heads <= 0 || head_dim <= 0 ||
        head_dim % 2 != 0 ||
        position < 0 ||
        !std::isfinite(theta_base) ||
        theta_base <= 0.0f) {
        throw std::invalid_argument(
            "Invalid RoPE arguments");
    }

    constexpr int threads = 128;
    int half = head_dim / 2;

    dim3 grid(
        heads,
        (half + threads - 1) / threads
    );

    rope_kernel<float><<<grid, threads, 0, stream>>>(
        input, output, head_dim,
        position, theta_base);

    CUDA_CHECK(cudaGetLastError());
}

void apply_rope_batch(
    const float* input,
    float* output,
    int tokens,
    int heads,
    int head_dim,
    int position_start,
    float theta_base,
    cudaStream_t stream
) {
    if (!input || !output ||
        tokens <= 0 ||
        heads <= 0 ||
        head_dim <= 0 ||
        head_dim % 2 != 0 ||
        position_start < 0 ||
        position_start >
            std::numeric_limits<int>::max() - (tokens - 1) ||
        !std::isfinite(theta_base) ||
        theta_base <= 0.0f) {
        throw std::invalid_argument(
            "Invalid batched RoPE arguments");
    }

    constexpr int threads = 128;
    int half = head_dim / 2;
    dim3 grid(
        heads,
        tokens,
        (half + threads - 1) / threads
    );

    rope_batch_kernel<float><<<grid, threads, 0, stream>>>(
        input, output, heads,
        head_dim, position_start, theta_base);

    CUDA_CHECK(cudaGetLastError());
}

void apply_rope_fp16(
    const __half* input,
    __half* output,
    int heads,
    int head_dim,
    int position,
    float theta_base,
    cudaStream_t stream
) {
    if (!input || !output ||
        heads <= 0 || head_dim <= 0 ||
        head_dim % 2 != 0 ||
        position < 0 ||
        !std::isfinite(theta_base) ||
        theta_base <= 0.0f) {
        throw std::invalid_argument(
            "Invalid FP16 RoPE arguments");
    }

    constexpr int threads = 128;
    int half = head_dim / 2;
    dim3 grid(heads, (half + threads - 1) / threads);

    rope_kernel<__half><<<grid, threads, 0, stream>>>(
        input, output, head_dim, position, theta_base);
    CUDA_CHECK(cudaGetLastError());
}

void apply_rope_batch_fp16(
    const __half* input,
    __half* output,
    int tokens,
    int heads,
    int head_dim,
    int position_start,
    float theta_base,
    cudaStream_t stream
) {
    if (!input || !output ||
        tokens <= 0 ||
        heads <= 0 ||
        head_dim <= 0 ||
        head_dim % 2 != 0 ||
        position_start < 0 ||
        position_start >
            std::numeric_limits<int>::max() - (tokens - 1) ||
        !std::isfinite(theta_base) ||
        theta_base <= 0.0f) {
        throw std::invalid_argument(
            "Invalid batched FP16 RoPE arguments");
    }

    constexpr int threads = 128;
    int half = head_dim / 2;
    dim3 grid(
        heads,
        tokens,
        (half + threads - 1) / threads
    );

    rope_batch_kernel<__half><<<grid, threads, 0, stream>>>(
        input, output, heads, head_dim,
        position_start, theta_base);
    CUDA_CHECK(cudaGetLastError());
}

}
