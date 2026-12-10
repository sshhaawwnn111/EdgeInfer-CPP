
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace edgeinfer {

// One token, layout [heads, head_dim].
// Input and output must be GPU pointers.
// Qwen2.5 split-half RoPE.
void apply_rope(
    const float* input,
    float* output,
    int heads,
    int head_dim,
    int position,
    float theta_base = 1000000.0f,
    cudaStream_t stream = nullptr
);

// Multiple tokens, layout [tokens, heads, head_dim].
// Positions are position_start through position_start + tokens - 1.
void apply_rope_batch(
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
    int heads,
    int head_dim,
    int position,
    float theta_base = 1000000.0f,
    cudaStream_t stream = nullptr
);

void apply_rope_batch_fp16(
    const __half* input,
    __half* output,
    int tokens,
    int heads,
    int head_dim,
    int position_start,
    float theta_base = 1000000.0f,
    cudaStream_t stream = nullptr
);

}
