
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace edgeinfer {

// The FP32 variants use device FP32 tensors.
// FP16 variants use device FP16 tensors and FP32 intermediate arithmetic.

// Apply RMSNorm independently to each row of [tokens, hidden].
// tokens=1 is the single-token decode case.
void rmsnorm_fp32(
    const float* x, const float* gamma, float* out,
    int tokens, int hidden, float eps = 1e-6f,
    cudaStream_t stream = nullptr);

void bias_add_fp32(
    float* x, const float* bias, int tokens, int features,
    cudaStream_t stream = nullptr);

void residual_add_fp32(
    const float* x, const float* residual, float* out,
    int n, cudaStream_t stream = nullptr);

void split_qkv_fp32(
    const float* qkv, float* q, float* k, float* v,
    int tokens, int q_features, int kv_features,
    cudaStream_t stream = nullptr);

void silu_mul_interleaved_fp32(
    const float* gate_up, float* out,
    int tokens, int features,
    cudaStream_t stream = nullptr);

// FP16 storage with FP32 intermediate arithmetic and reductions.
void rmsnorm_fp16(
    const __half* x, const __half* gamma, __half* out,
    int tokens, int hidden, float eps = 1e-6f,
    cudaStream_t stream = nullptr);

void bias_add_fp16(
    __half* x, const __half* bias, int tokens, int features,
    cudaStream_t stream = nullptr);

void residual_add_fp16(
    const __half* x, const __half* residual, __half* out,
    int n, cudaStream_t stream = nullptr);

void split_qkv_fp16(
    const __half* qkv, __half* q, __half* k, __half* v,
    int tokens, int q_features, int kv_features,
    cudaStream_t stream = nullptr);

void silu_mul_interleaved_fp16(
    const __half* gate_up, __half* out,
    int tokens, int features,
    cudaStream_t stream = nullptr);

void append_kv_cache_fp32(
    const float* keys, const float* values,
    float* key_cache, float* value_cache,
    const int* position, int elements_per_token,
    cudaStream_t stream = nullptr);

void append_kv_cache_fp16(
    const __half* keys, const __half* values,
    __half* key_cache, __half* value_cache,
    const int* position, int elements_per_token,
    cudaStream_t stream = nullptr);

}
