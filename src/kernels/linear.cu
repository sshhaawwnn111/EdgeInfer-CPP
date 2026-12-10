
#include "edgeinfer/kernels/linear.h"

#include <stdexcept>

namespace edgeinfer {

void linear_fp32(
    cublasHandle_t handle,
    const float* x,
    const float* weight,
    float* output,
    int tokens,
    int in_features,
    int out_features
) {
    if (!handle || !x || !weight || !output ||
        tokens <= 0 ||
        in_features <= 0 ||
        out_features <= 0) {
        throw std::invalid_argument(
            "Invalid Linear arguments"
        );
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // Desired row-major:
    // Y[tokens, out] = X[tokens, in] * W[out, in]^T
    //
    // cuBLAS column-major interpretation:
    // Y_col[out, tokens] =
    //     transpose(W_col[in, out]) * X_col[in, tokens]
    //
    // Therefore use CUBLAS_OP_T for W, means transpose.
    // and CUBLAS_OP_N for X, means do nothing.

    check_cublas(
        cublasSgemm(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,

            out_features,  // m
            tokens,        // n
            in_features,   // k

            &alpha,

            weight,
            in_features,   // lda

            x,
            in_features,   // ldb

            &beta,

            output,
            out_features   // ldc
        ),
        "cublasSgemm"
    );
}

void linear_fp16(
    cublasHandle_t handle,
    const __half* x,
    const __half* weight,
    __half* output,
    int tokens,
    int in_features,
    int out_features
) {
    if (!handle || !x || !weight || !output ||
        tokens <= 0 ||
        in_features <= 0 ||
        out_features <= 0) {
        throw std::invalid_argument(
            "Invalid FP16 Linear arguments"
        );
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    check_cublas(
        cublasGemmEx(
            handle,                       // cuBLAS context
            CUBLAS_OP_T,                  // transpose A (weight)
            CUBLAS_OP_N,                  // do not transpose B (input)

            out_features,                 // m: output features
            tokens,                       // n: number of tokens
            in_features,                  // k: reduction dimension

            &alpha,

            weight,                       // A: [in_features, out_features] in column-major view
            CUDA_R_16F,                   // A element type
            in_features,                  // lda: leading dimension of A

            x,                            // B: [in_features, tokens] in column-major view
            CUDA_R_16F,                   // B element type
            in_features,                  // ldb: leading dimension of B

            &beta,
            
            output,                       // C: [out_features, tokens] in column-major view
            CUDA_R_16F,                   // C / output element type
            out_features,                 // ldc: leading dimension of C

            CUBLAS_COMPUTE_32F,           // FP32 compute / accumulation precision
            CUBLAS_GEMM_DEFAULT_TENSOR_OP // let cuBLAS select a Tensor Core-capable algorithm
        ),
        "cublasGemmEx"
    );
}

}
