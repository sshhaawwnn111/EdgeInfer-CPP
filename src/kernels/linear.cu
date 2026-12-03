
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

}
