
#include "edgeinfer/kernels/transformer_ops.h"
#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/core/cuda_check.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

bool compare(
    const std::vector<float>& expected,
    const std::vector<float>& actual,
    const char* name)
{
    float max_error = 0.0f;
    int failures = 0;

    if (expected.size() != actual.size()) return false;

    for (size_t i = 0; i < expected.size(); ++i) {
        float error = std::abs(expected[i] - actual[i]);
        max_error = std::max(max_error, error);

        float tolerance =
            1e-5f + 1e-5f * std::abs(expected[i]);

        if (!std::isfinite(actual[i]) ||
            error > tolerance)
            ++failures;
    }

    std::cout << name
              << " max_error=" << max_error
              << " failures=" << failures
              << (failures == 0 ? " PASS" : " FAIL")
              << "\n";

    return failures == 0;
}

int main() {
    try {
        constexpr int H = 896;
        constexpr int M = 4864;

        std::vector<float> x(H), gamma(H), bias(H);
        std::vector<float> gate(M), up(M);

        for (int i = 0; i < H; ++i) {
            x[i] = std::sin(i * 0.017f);
            gamma[i] = 0.8f + (i % 11) * 0.02f;
            bias[i] = std::cos(i * 0.013f) * 0.1f;
        }

        for (int i = 0; i < M; ++i) {
            gate[i] = std::sin(i * 0.021f);
            up[i] = std::cos(i * 0.019f);
        }

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer dg(H * sizeof(float));
        CudaBuffer db(H * sizeof(float));
        CudaBuffer dout(H * sizeof(float));
        CudaBuffer dgate(M * sizeof(float));
        CudaBuffer dup(M * sizeof(float));
        CudaBuffer dmlp(M * sizeof(float));

        dx.copy_from_host(x.data(), H * sizeof(float));
        dg.copy_from_host(gamma.data(), H * sizeof(float));
        db.copy_from_host(bias.data(), H * sizeof(float));
        dgate.copy_from_host(gate.data(), M * sizeof(float));
        dup.copy_from_host(up.data(), M * sizeof(float));

        bool all_pass = true;

        // RMSNorm
        std::vector<float> ref(H), actual(H);
        double sum = 0.0;
        for (float v : x)
            sum += double(v) * v;

        double scale = 1.0 / std::sqrt(sum / H + 1e-6);
        for (int i = 0; i < H; ++i)
            ref[i] = float(double(x[i]) * scale * gamma[i]);

        edgeinfer::rmsnorm_fp32(
            dx.as<float>(), dg.as<float>(),
            dout.as<float>(), H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dout.copy_to_host(actual.data(), H * sizeof(float));
        all_pass &= compare(ref, actual, "RMSNorm");

        // Bias Add: modifies the GPU input in place
        edgeinfer::bias_add_fp32(
            dx.as<float>(), db.as<float>(), H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dx.copy_to_host(actual.data(), H * sizeof(float));

        for (int i = 0; i < H; ++i)
            ref[i] = x[i] + bias[i];

        all_pass &= compare(ref, actual, "Bias Add");

        // Restore original x for the residual test
        dx.copy_from_host(x.data(), H * sizeof(float));

        // SwiGLU activation
        std::vector<float> mlp_ref(M), mlp_actual(M);
        for (int i = 0; i < M; ++i) {
            double v = gate[i];
            mlp_ref[i] = float(
                (v / (1.0 + std::exp(-v))) * up[i]);
        }

        edgeinfer::silu_mul_fp32(
            dgate.as<float>(), dup.as<float>(),
            dmlp.as<float>(), M);

        CUDA_CHECK(cudaDeviceSynchronize());
        dmlp.copy_to_host(
            mlp_actual.data(), M * sizeof(float));

        all_pass &= compare(
            mlp_ref, mlp_actual, "SiLU Mul");

        // Residual Add
        edgeinfer::residual_add_fp32(
            dx.as<float>(), db.as<float>(),
            dout.as<float>(), H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dout.copy_to_host(actual.data(), H * sizeof(float));

        for (int i = 0; i < H; ++i)
            ref[i] = x[i] + bias[i];

        all_pass &= compare(ref, actual, "Residual Add");

        std::cout << "\nFinal result: "
                  << (all_pass ? "ALL PASS" : "FAIL")
                  << "\n";

        return all_pass ? 0 : 1;
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
