
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace edgeinfer {

// Apply Qwen2.5 split-half RoPE to [tokens, heads, head_dim].
// tokens=1 is the single-token decode case.
void apply_rope(
    const float* input,
    float* output,
    int tokens,
    int heads,
    int head_dim,
    int position_start,
    float theta_base = 1000000.0f,
    cudaStream_t stream = nullptr
);

// FP16 storage with FP32 angle and rotation arithmetic.
void apply_rope_fp16(
    const __half* input,
    __half* output,
    int tokens,
    int heads,
    int head_dim,
    int position_start,
    float theta_base = 1000000.0f,
    cudaStream_t stream = nullptr
);

void apply_rope_dynamic(
    const float* input,
    float* output,
    int heads,
    int head_dim,
    const int* position,
    cudaStream_t stream = nullptr
);

void apply_rope_dynamic(
    const __half* input,
    __half* output,
    int heads,
    int head_dim,
    const int* position,
    cudaStream_t stream = nullptr
);

}
