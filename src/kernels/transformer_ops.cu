
#include "edgeinfer/kernels/transformer_ops.h"
#include "edgeinfer/core/cuda_check.h"
#include <stdexcept>
#include <cmath>

namespace edgeinfer {

__global__ void rmsnorm_kernel(
    const float* x, const float* gamma,
    float* out, int n, float eps)
{
    __shared__ float sums[256];
    int tid = threadIdx.x;
    float sum = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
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

    float scale = rsqrtf(sums[0] / n + eps);

    for (int i = tid; i < n; i += blockDim.x)
        out[i] = x[i] * scale * gamma[i];
}

__global__ void bias_kernel(
    float* x, const float* bias, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) x[i] += bias[i];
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

void bias_add_fp32(
    float* x, const float* bias, int n, cudaStream_t stream)
{
    if (!x || !bias || n <= 0)
        throw std::invalid_argument("Invalid Bias args");

    bias_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        x, bias, n);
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

}
