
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

    // Non-constant, asymmetric test data.
    for (size_t i = 0; i < x_count; ++i) {
        x[i] = 0.3f * std::sin(i * 0.017f)
             + 0.1f * std::cos(i * 0.031f);
    }

    for (size_t i = 0; i < w_count; ++i) {
        w[i] = 0.2f * std::sin(i * 0.013f)
             - 0.1f * std::cos(i * 0.023f);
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

    dx.copy_from_host(
        x.data(), x_count * sizeof(float));

    dw.copy_from_host(
        w.data(), w_count * sizeof(float));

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

    float max_error = 0.0f;
    int failures = 0;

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
    }

    bool passed = failures == 0;

    std::cout
        << "Linear "
        << tokens << "x" << in_features
        << " -> " << out_features
        << " max_error=" << max_error
        << " failures=" << failures
        << " " << (passed ? "PASS" : "FAIL")
        << "\n";

    return passed;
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
