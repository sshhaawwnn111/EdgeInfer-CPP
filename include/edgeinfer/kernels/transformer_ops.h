
#pragma once
#include <cuda_runtime.h>

namespace edgeinfer {

// All tensors are device FP32 pointers.
// The first version processes one token.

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

}
