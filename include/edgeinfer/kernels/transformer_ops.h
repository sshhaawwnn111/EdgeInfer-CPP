
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace edgeinfer {

// The FP32 variants use device FP32 tensors.
// FP16 variants use device FP16 tensors and FP32 intermediate arithmetic.

void rmsnorm_fp32(
    const float* x, const float* gamma, float* out,
    int hidden, float eps = 1e-6f,
    cudaStream_t stream = nullptr);

// Apply RMSNorm independently to each row of [tokens, hidden].
void rmsnorm_batch_fp32(
    const float* x, const float* gamma, float* out,
    int tokens, int hidden, float eps = 1e-6f,
    cudaStream_t stream = nullptr);

void bias_add_fp32(
    float* x, const float* bias, int n,
    cudaStream_t stream = nullptr);

// Add one [features] bias vector to every row of [tokens, features].
void bias_add_batch_fp32(
    float* x, const float* bias, int tokens, int features,
    cudaStream_t stream = nullptr);

void silu_mul_fp32(
    const float* gate, const float* up, float* out,
    int n, cudaStream_t stream = nullptr);

void residual_add_fp32(
    const float* x, const float* residual, float* out,
    int n, cudaStream_t stream = nullptr);

// FP16 storage with FP32 intermediate arithmetic and reductions.
void rmsnorm_fp16(
    const __half* x, const __half* gamma, __half* out,
    int hidden, float eps = 1e-6f,
    cudaStream_t stream = nullptr);

void rmsnorm_batch_fp16(
    const __half* x, const __half* gamma, __half* out,
    int tokens, int hidden, float eps = 1e-6f,
    cudaStream_t stream = nullptr);

void bias_add_fp16(
    __half* x, const __half* bias, int n,
    cudaStream_t stream = nullptr);

void bias_add_batch_fp16(
    __half* x, const __half* bias, int tokens, int features,
    cudaStream_t stream = nullptr);

void silu_mul_fp16(
    const __half* gate, const __half* up, __half* out,
    int n, cudaStream_t stream = nullptr);

void residual_add_fp16(
    const __half* x, const __half* residual, __half* out,
    int n, cudaStream_t stream = nullptr);

}
