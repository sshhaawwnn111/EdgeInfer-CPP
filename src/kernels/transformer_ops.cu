
#include "edgeinfer/kernels/transformer_ops.h"
#include "edgeinfer/core/cuda_check.h"
#include <stdexcept>
#include <cmath>
#include <limits>

namespace edgeinfer {

__global__ void rmsnorm_kernel(
    const float* x, const float* gamma,
    float* out, int hidden, float eps)
{
    __shared__ float sums[256];
    int tid = threadIdx.x;
    float sum = 0.0f;

    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        sum += v * v;
    }

    sums[tid] = sum;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride)
            sums[tid] += sums[tid + stride];
        __syncthreads();
    }

    float scale = rsqrtf(sums[0] / hidden + eps);

    for (int i = tid; i < hidden; i += blockDim.x)
        out[i] = x[i] * scale * gamma[i];
}

__global__ void rmsnorm_batch_kernel(
    const float* x,
    const float* gamma,
    float* out,
    int hidden,
    float eps
) {
    __shared__ float sums[256];
    int token = blockIdx.x;
    int tid = threadIdx.x;
    const float* row_x = x + token * hidden;
    float* row_out = out + token * hidden;
    float sum = 0.0f;

    for (int i = tid; i < hidden; i += blockDim.x) {
        float value = row_x[i];
        sum += value * value;
    }

    sums[tid] = sum;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
        }
        __syncthreads();
    }

    float scale = rsqrtf(sums[0] / hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        row_out[i] = row_x[i] * scale * gamma[i];
    }
}

__global__ void bias_kernel(
    float* x, const float* bias, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) x[i] += bias[i];
}

__global__ void bias_batch_kernel(
    float* x, const float* bias, int n, int features)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += bias[i % features];
}


// operator fusion: silu_mul
__global__ void silu_mul_kernel(
    const float* gate, const float* up,
    float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = gate[i];
        float silu = v / (1.0f + expf(-v));
        out[i] = silu * up[i];
    }
}

__global__ void residual_kernel(
    const float* x, const float* residual,
    float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + residual[i];
}

__global__ void rmsnorm_fp16_kernel(
    const __half* x, const __half* gamma,
    __half* out, int hidden, float eps)
{
    __shared__ float sums[256];
    int tid = threadIdx.x;
    float sum = 0.0f;

    for (int i = tid; i < hidden; i += blockDim.x) {
        float value = __half2float(x[i]);
        sum += value * value;
    }

    sums[tid] = sum;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride)
            sums[tid] += sums[tid + stride];
        __syncthreads();
    }

    float scale = rsqrtf(sums[0] / hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        float value = __half2float(x[i]);
        float weight = __half2float(gamma[i]);
        out[i] = __float2half_rn(value * scale * weight);
    }
}

__global__ void rmsnorm_batch_fp16_kernel(
    const __half* x,
    const __half* gamma,
    __half* out,
    int hidden,
    float eps
) {
    __shared__ float sums[256];
    int token = blockIdx.x;
    int tid = threadIdx.x;
    const __half* row_x = x + token * hidden;
    __half* row_out = out + token * hidden;
    float sum = 0.0f;

    for (int i = tid; i < hidden; i += blockDim.x) {
        float value = __half2float(row_x[i]);
        sum += value * value;
    }

    sums[tid] = sum;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sums[tid] += sums[tid + stride];
        }
        __syncthreads();
    }

    float scale = rsqrtf(sums[0] / hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        float value = __half2float(row_x[i]);
        float weight = __half2float(gamma[i]);
        row_out[i] = __float2half_rn(value * scale * weight);
    }
}

__global__ void bias_fp16_kernel(
    __half* x, const __half* bias, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float value = __half2float(x[i]);
        float offset = __half2float(bias[i]);
        x[i] = __float2half_rn(value + offset);
    }
}

__global__ void bias_batch_fp16_kernel(
    __half* x, const __half* bias, int n, int features)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float value = __half2float(x[i]);
        float offset = __half2float(bias[i % features]);
        x[i] = __float2half_rn(value + offset);
    }
}

__global__ void silu_mul_fp16_kernel(
    const __half* gate, const __half* up,
    __half* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float value = __half2float(gate[i]);
        float other = __half2float(up[i]);
        float silu = value / (1.0f + expf(-value));
        out[i] = __float2half_rn(silu * other);
    }
}

__global__ void residual_fp16_kernel(
    const __half* x, const __half* residual,
    __half* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float value = __half2float(x[i]);
        float other = __half2float(residual[i]);
        out[i] = __float2half_rn(value + other);
    }
}

void rmsnorm_fp32(
    const float* x, const float* gamma, float* out,
    int hidden, float eps, cudaStream_t stream)
{
    if (!x || !gamma || !out || hidden <= 0 ||
        !std::isfinite(eps) || eps <= 0)
        throw std::invalid_argument("Invalid RMSNorm args");

    rmsnorm_kernel<<<1, 256, 0, stream>>>(
        x, gamma, out, hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_batch_fp32(
    const float* x,
    const float* gamma,
    float* out,
    int tokens,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    if (!x || !gamma || !out ||
        tokens <= 0 || hidden <= 0 ||
        tokens > std::numeric_limits<int>::max() / hidden ||
        !std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument(
            "Invalid batched RMSNorm args");
    }

    rmsnorm_batch_kernel<<<tokens, 256, 0, stream>>>(
        x, gamma, out, hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

void bias_add_fp32(
    float* x, const float* bias, int n, cudaStream_t stream)
{
    if (!x || !bias || n <= 0)
        throw std::invalid_argument("Invalid Bias args");

    bias_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, bias, n);
    CUDA_CHECK(cudaGetLastError());
}

void bias_add_batch_fp32(
    float* x, const float* bias,
    int tokens, int features, cudaStream_t stream)
{
    if (!x || !bias || tokens <= 0 || features <= 0 ||
        tokens > std::numeric_limits<int>::max() / features) {
        throw std::invalid_argument(
            "Invalid batched Bias args");
    }

    int n = tokens * features;
    bias_batch_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, bias, n, features);
    CUDA_CHECK(cudaGetLastError());
}

void silu_mul_fp32(
    const float* gate, const float* up, float* out,
    int n, cudaStream_t stream)
{
    if (!gate || !up || !out || n <= 0)
        throw std::invalid_argument("Invalid SwiGLU args");

    silu_mul_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        gate, up, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void residual_add_fp32(
    const float* x, const float* residual, float* out,
    int n, cudaStream_t stream)
{
    if (!x || !residual || !out || n <= 0)
        throw std::invalid_argument("Invalid Residual args");

    residual_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, residual, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_fp16(
    const __half* x, const __half* gamma, __half* out,
    int hidden, float eps, cudaStream_t stream)
{
    if (!x || !gamma || !out || hidden <= 0 ||
        !std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("Invalid FP16 RMSNorm args");
    }

    rmsnorm_fp16_kernel<<<1, 256, 0, stream>>>(
        x, gamma, out, hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_batch_fp16(
    const __half* x,
    const __half* gamma,
    __half* out,
    int tokens,
    int hidden,
    float eps,
    cudaStream_t stream
) {
    if (!x || !gamma || !out ||
        tokens <= 0 || hidden <= 0 ||
        tokens > std::numeric_limits<int>::max() / hidden ||
        !std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument(
            "Invalid batched FP16 RMSNorm args");
    }

    rmsnorm_batch_fp16_kernel<<<tokens, 256, 0, stream>>>(
        x, gamma, out, hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

void bias_add_fp16(
    __half* x, const __half* bias, int n, cudaStream_t stream)
{
    if (!x || !bias || n <= 0) {
        throw std::invalid_argument("Invalid FP16 Bias args");
    }

    bias_fp16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, bias, n);
    CUDA_CHECK(cudaGetLastError());
}

void bias_add_batch_fp16(
    __half* x, const __half* bias,
    int tokens, int features, cudaStream_t stream)
{
    if (!x || !bias || tokens <= 0 || features <= 0 ||
        tokens > std::numeric_limits<int>::max() / features) {
        throw std::invalid_argument(
            "Invalid batched FP16 Bias args");
    }

    int n = tokens * features;
    bias_batch_fp16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, bias, n, features);
    CUDA_CHECK(cudaGetLastError());
}

void silu_mul_fp16(
    const __half* gate, const __half* up, __half* out,
    int n, cudaStream_t stream)
{
    if (!gate || !up || !out || n <= 0) {
        throw std::invalid_argument("Invalid FP16 SwiGLU args");
    }

    silu_mul_fp16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        gate, up, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void residual_add_fp16(
    const __half* x, const __half* residual, __half* out,
    int n, cudaStream_t stream)
{
    if (!x || !residual || !out || n <= 0) {
        throw std::invalid_argument("Invalid FP16 Residual args");
    }

    residual_fp16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, residual, out, n);
    CUDA_CHECK(cudaGetLastError());
}

}
