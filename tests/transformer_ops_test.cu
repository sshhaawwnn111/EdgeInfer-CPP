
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

std::vector<__half> to_fp16(const std::vector<float>& values) {
    std::vector<__half> result(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        result[i] = __float2half(values[i]);
    }
    return result;
}

bool compare_fp16(
    const std::vector<float>& expected,
    const std::vector<__half>& actual,
    const char* name)
{
    if (expected.size() != actual.size()) return false;

    float max_error = 0.0f;
    int failures = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float value = __half2float(actual[i]);
        const float error = std::abs(expected[i] - value);
        const float tolerance =
            3e-3f + 2e-3f * std::abs(expected[i]);
        max_error = std::max(max_error, error);

        if (!std::isfinite(value) || error > tolerance) {
            ++failures;
        }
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

        const std::vector<__half> x_fp16 = to_fp16(x);
        const std::vector<__half> gamma_fp16 = to_fp16(gamma);
        const std::vector<__half> bias_fp16 = to_fp16(bias);
        const std::vector<__half> gate_fp16 = to_fp16(gate);
        const std::vector<__half> up_fp16 = to_fp16(up);

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer dg(H * sizeof(float));
        CudaBuffer db(H * sizeof(float));
        CudaBuffer dout(H * sizeof(float));
        CudaBuffer dgate(M * sizeof(float));
        CudaBuffer dup(M * sizeof(float));
        CudaBuffer dmlp(M * sizeof(float));
        CudaBuffer dx_fp16(H * sizeof(__half));
        CudaBuffer dg_fp16(H * sizeof(__half));
        CudaBuffer db_fp16(H * sizeof(__half));
        CudaBuffer dout_fp16(H * sizeof(__half));
        CudaBuffer dgate_fp16(M * sizeof(__half));
        CudaBuffer dup_fp16(M * sizeof(__half));
        CudaBuffer dmlp_fp16(M * sizeof(__half));

        dx.copy_from_host(x.data(), H * sizeof(float));
        dg.copy_from_host(gamma.data(), H * sizeof(float));
        db.copy_from_host(bias.data(), H * sizeof(float));
        dgate.copy_from_host(gate.data(), M * sizeof(float));
        dup.copy_from_host(up.data(), M * sizeof(float));
        dx_fp16.copy_from_host(
            x_fp16.data(), H * sizeof(__half));
        dg_fp16.copy_from_host(
            gamma_fp16.data(), H * sizeof(__half));
        db_fp16.copy_from_host(
            bias_fp16.data(), H * sizeof(__half));
        dgate_fp16.copy_from_host(
            gate_fp16.data(), M * sizeof(__half));
        dup_fp16.copy_from_host(
            up_fp16.data(), M * sizeof(__half));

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

        // FP16 storage with FP32 arithmetic inside each operator
        std::vector<__half> actual_fp16(H);
        double fp16_norm_sum = 0.0;
        for (float value : x) {
            fp16_norm_sum += double(value) * value;
        }
        const double fp16_norm_scale =
            1.0 / std::sqrt(fp16_norm_sum / H + 1e-6);
        for (int i = 0; i < H; ++i) {
            ref[i] = static_cast<float>(
                double(x[i]) * fp16_norm_scale * gamma[i]);
        }

        edgeinfer::rmsnorm_fp16(
            dx_fp16.as<__half>(), dg_fp16.as<__half>(),
            dout_fp16.as<__half>(), H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dout_fp16.copy_to_host(
            actual_fp16.data(), H * sizeof(__half));
        all_pass &= compare_fp16(
            ref, actual_fp16, "FP16 RMSNorm");

        edgeinfer::bias_add_fp16(
            dx_fp16.as<__half>(), db_fp16.as<__half>(), H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dx_fp16.copy_to_host(
            actual_fp16.data(), H * sizeof(__half));
        for (int i = 0; i < H; ++i) {
            ref[i] = x[i] + bias[i];
        }
        all_pass &= compare_fp16(
            ref, actual_fp16, "FP16 Bias Add");

        edgeinfer::silu_mul_fp16(
            dgate_fp16.as<__half>(), dup_fp16.as<__half>(),
            dmlp_fp16.as<__half>(), M);

        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> mlp_actual_fp16(M);
        dmlp_fp16.copy_to_host(
            mlp_actual_fp16.data(), M * sizeof(__half));
        all_pass &= compare_fp16(
            mlp_ref, mlp_actual_fp16, "FP16 SiLU Mul");

        dx_fp16.copy_from_host(
            x_fp16.data(), H * sizeof(__half));
        edgeinfer::residual_add_fp16(
            dx_fp16.as<__half>(), db_fp16.as<__half>(),
            dout_fp16.as<__half>(), H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dout_fp16.copy_to_host(
            actual_fp16.data(), H * sizeof(__half));
        all_pass &= compare_fp16(
            ref, actual_fp16, "FP16 Residual Add");

        constexpr int TOKENS = 3;
        std::vector<float> batch_x(TOKENS * H);
        std::vector<float> batch_norm_ref(TOKENS * H);
        std::vector<float> batch_bias_ref(TOKENS * H);
        for (int token = 0; token < TOKENS; ++token) {
            for (int i = 0; i < H; ++i) {
                const int index = token * H + i;
                batch_x[index] = std::sin((i + token * 7) * 0.017f);
            }

            double batch_sum = 0.0;
            for (int i = 0; i < H; ++i) {
                const double value = batch_x[token * H + i];
                batch_sum += value * value;
            }
            const double batch_scale =
                1.0 / std::sqrt(batch_sum / H + 1e-6);

            for (int i = 0; i < H; ++i) {
                const int index = token * H + i;
                batch_norm_ref[index] = static_cast<float>(
                    batch_x[index] * batch_scale * gamma[i]);
                batch_bias_ref[index] = batch_x[index] + bias[i];
            }
        }

        const std::vector<__half> batch_x_fp16 = to_fp16(batch_x);
        CudaBuffer batch_x_device(
            batch_x.size() * sizeof(__half));
        CudaBuffer batch_norm_device(
            batch_x.size() * sizeof(__half));
        batch_x_device.copy_from_host(
            batch_x_fp16.data(),
            batch_x_fp16.size() * sizeof(__half));

        edgeinfer::rmsnorm_batch_fp16(
            batch_x_device.as<__half>(),
            dg_fp16.as<__half>(),
            batch_norm_device.as<__half>(),
            TOKENS, H);

        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> batch_actual_fp16(batch_x.size());
        batch_norm_device.copy_to_host(
            batch_actual_fp16.data(),
            batch_actual_fp16.size() * sizeof(__half));
        all_pass &= compare_fp16(
            batch_norm_ref, batch_actual_fp16,
            "FP16 Batched RMSNorm");

        batch_x_device.copy_from_host(
            batch_x_fp16.data(),
            batch_x_fp16.size() * sizeof(__half));
        edgeinfer::bias_add_batch_fp16(
            batch_x_device.as<__half>(),
            db_fp16.as<__half>(),
            TOKENS, H);

        CUDA_CHECK(cudaDeviceSynchronize());
        batch_x_device.copy_to_host(
            batch_actual_fp16.data(),
            batch_actual_fp16.size() * sizeof(__half));
        all_pass &= compare_fp16(
            batch_bias_ref, batch_actual_fp16,
            "FP16 Batched Bias Add");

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
