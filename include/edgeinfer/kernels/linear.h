
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace edgeinfer {

inline void check_cublas(
    cublasStatus_t status,
    const char* operation
) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) +
            " failed, cuBLAS status=" +
            std::to_string(static_cast<int>(status))
        );
    }
}

// RAII wrapper for cuBLAS handle.
// Create once and reuse across multiple Linear calls.
class CublasHandle {
public:
    CublasHandle() {
        check_cublas(cublasCreate(&handle_), "cublasCreate");
    }

    ~CublasHandle() noexcept {
        if (handle_) {
            cublasDestroy(handle_);
        }
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    cublasHandle_t get() const {
        return handle_;
    }

    void set_stream(cudaStream_t stream) {
        check_cublas(
            cublasSetStream(handle_, stream),
            "cublasSetStream"
        );
    }

private:
    cublasHandle_t handle_ = nullptr;
};

// FP32 Linear without bias.
//
// X: [tokens, in_features]       row-major
// W: [out_features, in_features] row-major
// Y: [tokens, out_features]      row-major
//
// Y = X * transpose(W)
//
// All pointers must refer to GPU memory.
// Caller owns the buffers and the cuBLAS handle.
void linear_fp32(
    cublasHandle_t handle,
    const float* x,
    const float* weight,
    float* output,
    int tokens,
    int in_features,
    int out_features
);

// FP16-input Linear with FP32 accumulation and output.
//
// X: [tokens, in_features]       row-major FP16
// W: [out_features, in_features] row-major FP16
// Y: [tokens, out_features]      row-major FP16
//
// Callers with FP32 activations must convert them to FP16 before calling.
void linear_fp16(
    cublasHandle_t handle,
    const __half* x,
    const __half* weight,
    __half* output,
    int tokens,
    int in_features,
    int out_features
);

}
