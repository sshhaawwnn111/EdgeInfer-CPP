
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/core/cuda_check.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

bool run_test(
    edgeinfer::CublasHandle& handle,
    int tokens,
    int in_features,
    int out_features
) {
    const size_t x_count =
        static_cast<size_t>(tokens) * in_features;

    const size_t w_count =
        static_cast<size_t>(out_features) * in_features;

    const size_t y_count =
        static_cast<size_t>(tokens) * out_features;

    std::vector<float> x(x_count);
    std::vector<float> w(w_count);
    std::vector<float> expected(y_count);
    std::vector<float> actual(y_count);
    std::vector<__half> x_fp16(x_count);
    std::vector<__half> w_fp16(w_count);
    std::vector<__half> actual_fp16(y_count);

    // Non-constant, asymmetric test data.
    for (size_t i = 0; i < x_count; ++i) {
        x[i] = 0.3f * std::sin(i * 0.017f)
             + 0.1f * std::cos(i * 0.031f);
    }

    for (size_t i = 0; i < w_count; ++i) {
        w[i] = 0.2f * std::sin(i * 0.013f)
             - 0.1f * std::cos(i * 0.023f);
        w_fp16[i] = __float2half(w[i]);
    }

    for (size_t i = 0; i < x_count; ++i) {
        x_fp16[i] = __float2half(x[i]);
    }

    // CPU reference: Y = X * W^T
    for (int t = 0; t < tokens; ++t) {
        for (int o = 0; o < out_features; ++o) {
            double sum = 0.0;

            for (int i = 0; i < in_features; ++i) {
                sum += static_cast<double>(
                    x[t * in_features + i]
                ) * static_cast<double>(
                    w[o * in_features + i]
                );
            }

            expected[t * out_features + o] =
                static_cast<float>(sum);
        }
    }

    CudaBuffer dx(x_count * sizeof(float));
    CudaBuffer dw(w_count * sizeof(float));
    CudaBuffer dy(y_count * sizeof(float));
    CudaBuffer dx_fp16(x_count * sizeof(__half));
    CudaBuffer dw_fp16(w_count * sizeof(__half));
    CudaBuffer dy_fp16(y_count * sizeof(__half));

    dx.copy_from_host(
        x.data(), x_count * sizeof(float));

    dw.copy_from_host(
        w.data(), w_count * sizeof(float));

    dx_fp16.copy_from_host(
        x_fp16.data(), x_count * sizeof(__half));

    dw_fp16.copy_from_host(
        w_fp16.data(), w_count * sizeof(__half));

    edgeinfer::linear_fp32(
        handle.get(),
        dx.as<float>(),
        dw.as<float>(),
        dy.as<float>(),
        tokens,
        in_features,
        out_features
    );

    CUDA_CHECK(cudaDeviceSynchronize());

    dy.copy_to_host(
        actual.data(), y_count * sizeof(float));

    edgeinfer::linear_fp16(
        handle.get(),
        dx_fp16.as<__half>(),
        dw_fp16.as<__half>(),
        dy_fp16.as<__half>(),
        tokens,
        in_features,
        out_features
    );

    CUDA_CHECK(cudaDeviceSynchronize());

    dy_fp16.copy_to_host(
        actual_fp16.data(), y_count * sizeof(__half));

    float max_error = 0.0f;
    int failures = 0;
    float max_fp16_error = 0.0f;
    int fp16_failures = 0;

    for (size_t i = 0; i < y_count; ++i) {
        float error = std::abs(
            expected[i] - actual[i]);

        max_error = std::max(max_error, error);

        float tolerance =
            2e-4f + 2e-4f * std::abs(expected[i]);

        if (!std::isfinite(actual[i]) ||
            error > tolerance) {
            ++failures;
        }

        const float fp16_output = __half2float(actual_fp16[i]);
        const float fp16_error = std::abs(
            expected[i] - fp16_output);
        max_fp16_error = std::max(
            max_fp16_error, fp16_error);

        const float fp16_tolerance =
            3e-3f + 2e-3f * std::abs(expected[i]);
        if (!std::isfinite(fp16_output) ||
            fp16_error > fp16_tolerance) {
            ++fp16_failures;
        }
    }

    bool passed = failures == 0;
    const bool fp16_passed = fp16_failures == 0;

    std::cout
        << "Linear "
        << tokens << "x" << in_features
        << " -> " << out_features
        << " max_error=" << max_error
        << " failures=" << failures
        << " " << (passed ? "PASS" : "FAIL")
        << "\n";

    std::cout
        << "Linear FP16 "
        << tokens << "x" << in_features
        << " -> " << out_features
        << " max_error=" << max_fp16_error
        << " failures=" << fp16_failures
        << " " << (fp16_passed ? "PASS" : "FAIL")
        << "\n";

    return passed && fp16_passed;
}

int main() {
    try {
        edgeinfer::CublasHandle handle;

        bool passed = true;

        passed = run_test(handle, 3, 5, 7)
                 && passed;

        passed = run_test(handle, 4, 896, 896)
                 && passed;

        passed = run_test(handle, 1, 896, 128)
                 && passed;

        passed = run_test(handle, 1, 896, 4864)
                 && passed;

        passed = run_test(handle, 1, 4864, 896)
                 && passed;

        std::cout
            << "\nFinal result: "
            << (passed ? "ALL PASS" : "FAIL")
            << "\n";

        return passed ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
