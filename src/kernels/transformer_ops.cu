
#include "edgeinfer/kernels/transformer_ops.h"
#include "edgeinfer/core/cuda_check.h"
#include <stdexcept>
#include <cmath>
#include <limits>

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
__global__ void rmsnorm_kernel(
    const T* x,
    const T* gamma,
    T* out,
    int hidden,
    float eps
) {
    __shared__ float sums[256];
    int token = blockIdx.x;
    int tid = threadIdx.x;
    const T* row_x = x + token * hidden;
    T* row_out = out + token * hidden;
    float sum = 0.0f;

    for (int i = tid; i < hidden; i += blockDim.x) {
        float value = to_float(row_x[i]);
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
        row_out[i] = from_float<T>(
            to_float(row_x[i]) * scale *
            to_float(gamma[i]));
    }
}

template <typename T>
__global__ void bias_kernel(
    T* x, const T* bias, int n, int features)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = from_float<T>(
            to_float(x[i]) + to_float(bias[i % features]));
    }
}

// might be redundant if we can use pointer shifting to avoid copying qkv into q, k, v
template <typename T>
__global__ void split_qkv_kernel(
    const T* qkv,
    T* q,
    T* k,
    T* v,
    int total_features,
    int q_features,
    int kv_features,
    int elements
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;

    int token = i / total_features;
    int feature = i - token * total_features;
    if (feature < q_features) {
        q[token * q_features + feature] = qkv[i];
    } else if (feature < q_features + kv_features) {
        int kv_feature = feature - q_features;
        k[token * kv_features + kv_feature] = qkv[i];
    } else {
        int kv_feature = feature - q_features - kv_features;
        v[token * kv_features + kv_feature] = qkv[i];
    }
}

template <typename T>
__global__ void silu_mul_interleaved_kernel(
    const T* gate_up,
    T* out,
    int features,
    int elements
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;

    int token = i / features;
    int feature = i - token * features;
    const T* row = gate_up + token * (2 * features);
    float gate = to_float(row[feature]);
    float silu = gate / (1.0f + expf(-gate));
    out[i] = from_float<T>(
        silu * to_float(row[features + feature]));
}

template <typename T>
__global__ void residual_kernel(
    const T* x, const T* residual,
    T* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = from_float<T>(
            to_float(x[i]) + to_float(residual[i]));
    }
}

template <typename T>
__global__ void append_kv_cache_kernel(
    const T* keys,
    const T* values,
    T* key_cache,
    T* value_cache,
    const int* position,
    int elements_per_token
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elements_per_token) {
        const int offset = *position * elements_per_token + index;
        key_cache[offset] = keys[index];
        value_cache[offset] = values[index];
    }
}

void rmsnorm_fp32(
    const float* x, const float* gamma, float* out,
    int tokens, int hidden, float eps, cudaStream_t stream)
{
    if (!x || !gamma || !out || tokens <= 0 || hidden <= 0 ||
        tokens > std::numeric_limits<int>::max() / hidden ||
        !std::isfinite(eps) || eps <= 0.0f)
        throw std::invalid_argument("Invalid RMSNorm args");

    rmsnorm_kernel<float><<<tokens, 256, 0, stream>>>(
        x, gamma, out, hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

void bias_add_fp32(
    float* x, const float* bias,
    int tokens, int features, cudaStream_t stream)
{
    if (!x || !bias || tokens <= 0 || features <= 0 ||
        tokens > std::numeric_limits<int>::max() / features)
        throw std::invalid_argument("Invalid Bias args");

    const int elements = tokens * features;
    bias_kernel<float>
        <<<(elements + 255) / 256, 256, 0, stream>>>(
            x, bias, elements, features);
    CUDA_CHECK(cudaGetLastError());
}

void residual_add_fp32(
    const float* x, const float* residual, float* out,
    int n, cudaStream_t stream)
{
    if (!x || !residual || !out || n <= 0)
        throw std::invalid_argument("Invalid Residual args");

    residual_kernel<float><<<(n + 255) / 256, 256, 0, stream>>>(
        x, residual, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_fp32(
    const float* qkv, float* q, float* k, float* v,
    int tokens, int q_features, int kv_features,
    cudaStream_t stream
) {
    if (!qkv || !q || !k || !v || tokens <= 0 ||
        q_features <= 0 || kv_features <= 0 ||
        kv_features > (std::numeric_limits<int>::max() - q_features) / 2) {
        throw std::invalid_argument("Invalid QKV split args");
    }

    const int total_features = q_features + 2 * kv_features;
    if (tokens > std::numeric_limits<int>::max() / total_features) {
        throw std::invalid_argument("QKV split size overflows");
    }

    const int elements = tokens * total_features;
    const int blocks = elements / 256 + (elements % 256 != 0);
    split_qkv_kernel<float><<<blocks, 256, 0, stream>>>(
        qkv, q, k, v, total_features, q_features,
        kv_features, elements);
    CUDA_CHECK(cudaGetLastError());
}

void silu_mul_interleaved_fp32(
    const float* gate_up, float* out,
    int tokens, int features, cudaStream_t stream
) {
    if (!gate_up || !out || tokens <= 0 || features <= 0 ||
        features > std::numeric_limits<int>::max() / 2 ||
        tokens > std::numeric_limits<int>::max() / (2 * features)) {
        throw std::invalid_argument(
            "Invalid interleaved SwiGLU args");
    }

    const int elements = tokens * features;
    const int blocks = elements / 256 + (elements % 256 != 0);
    silu_mul_interleaved_kernel<float>
        <<<blocks, 256, 0, stream>>>(
            gate_up, out, features, elements);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_fp16(
    const __half* x, const __half* gamma, __half* out,
    int tokens, int hidden, float eps, cudaStream_t stream)
{
    if (!x || !gamma || !out || tokens <= 0 || hidden <= 0 ||
        tokens > std::numeric_limits<int>::max() / hidden ||
        !std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("Invalid FP16 RMSNorm args");
    }

    rmsnorm_kernel<__half><<<tokens, 256, 0, stream>>>(
        x, gamma, out, hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

void bias_add_fp16(
    __half* x, const __half* bias,
    int tokens, int features, cudaStream_t stream)
{
    if (!x || !bias || tokens <= 0 || features <= 0 ||
        tokens > std::numeric_limits<int>::max() / features) {
        throw std::invalid_argument("Invalid FP16 Bias args");
    }

    const int elements = tokens * features;
    bias_kernel<__half>
        <<<(elements + 255) / 256, 256, 0, stream>>>(
            x, bias, elements, features);
    CUDA_CHECK(cudaGetLastError());
}

void residual_add_fp16(
    const __half* x, const __half* residual, __half* out,
    int n, cudaStream_t stream)
{
    if (!x || !residual || !out || n <= 0) {
        throw std::invalid_argument("Invalid FP16 Residual args");
    }

    residual_kernel<__half><<<(n + 255) / 256, 256, 0, stream>>>(
        x, residual, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_fp16(
    const __half* qkv, __half* q, __half* k, __half* v,
    int tokens, int q_features, int kv_features,
    cudaStream_t stream
) {
    if (!qkv || !q || !k || !v || tokens <= 0 ||
        q_features <= 0 || kv_features <= 0 ||
        kv_features > (std::numeric_limits<int>::max() - q_features) / 2) {
        throw std::invalid_argument("Invalid FP16 QKV split args");
    }

    const int total_features = q_features + 2 * kv_features;
    if (tokens > std::numeric_limits<int>::max() / total_features) {
        throw std::invalid_argument("FP16 QKV split size overflows");
    }

    const int elements = tokens * total_features;
    const int blocks = elements / 256 + (elements % 256 != 0);
    split_qkv_kernel<__half>
        <<<blocks, 256, 0, stream>>>(
            qkv, q, k, v, total_features, q_features,
            kv_features, elements);
    CUDA_CHECK(cudaGetLastError());
}

void silu_mul_interleaved_fp16(
    const __half* gate_up, __half* out,
    int tokens, int features, cudaStream_t stream
) {
    if (!gate_up || !out || tokens <= 0 || features <= 0 ||
        features > std::numeric_limits<int>::max() / 2 ||
        tokens > std::numeric_limits<int>::max() / (2 * features)) {
        throw std::invalid_argument(
            "Invalid interleaved FP16 SwiGLU args");
    }

    const int elements = tokens * features;
    const int blocks = elements / 256 + (elements % 256 != 0);
    silu_mul_interleaved_kernel<__half>
        <<<blocks, 256, 0, stream>>>(
            gate_up, out, features, elements);
    CUDA_CHECK(cudaGetLastError());
}

void append_kv_cache_fp32(
    const float* keys, const float* values,
    float* key_cache, float* value_cache,
    const int* position, int elements_per_token,
    cudaStream_t stream
) {
    if (!keys || !values || !key_cache || !value_cache ||
        !position || elements_per_token <= 0) {
        throw std::invalid_argument(
            "Invalid FP32 KV-cache append arguments");
    }

    const int blocks =
        (elements_per_token + 255) / 256;
    append_kv_cache_kernel<float><<<blocks, 256, 0, stream>>>(
        keys, values, key_cache, value_cache,
        position, elements_per_token);
    CUDA_CHECK(cudaGetLastError());
}

void append_kv_cache_fp16(
    const __half* keys, const __half* values,
    __half* key_cache, __half* value_cache,
    const int* position, int elements_per_token,
    cudaStream_t stream
) {
    if (!keys || !values || !key_cache || !value_cache ||
        !position || elements_per_token <= 0) {
        throw std::invalid_argument(
            "Invalid FP16 KV-cache append arguments");
    }

    const int blocks =
        (elements_per_token + 255) / 256;
    append_kv_cache_kernel<__half><<<blocks, 256, 0, stream>>>(
        keys, values, key_cache, value_cache,
        position, elements_per_token);
    CUDA_CHECK(cudaGetLastError());
}

}
