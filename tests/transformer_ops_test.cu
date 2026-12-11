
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

        std::vector<float> x(H), gamma(H), bias(H);
        for (int i = 0; i < H; ++i) {
            x[i] = std::sin(i * 0.017f);
            gamma[i] = 0.8f + (i % 11) * 0.02f;
            bias[i] = std::cos(i * 0.013f) * 0.1f;
        }

        const std::vector<__half> x_fp16 = to_fp16(x);
        const std::vector<__half> gamma_fp16 = to_fp16(gamma);
        const std::vector<__half> bias_fp16 = to_fp16(bias);

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer dg(H * sizeof(float));
        CudaBuffer db(H * sizeof(float));
        CudaBuffer dout(H * sizeof(float));
        CudaBuffer dx_fp16(H * sizeof(__half));
        CudaBuffer dg_fp16(H * sizeof(__half));
        CudaBuffer db_fp16(H * sizeof(__half));
        CudaBuffer dout_fp16(H * sizeof(__half));

        dx.copy_from_host(x.data(), H * sizeof(float));
        dg.copy_from_host(gamma.data(), H * sizeof(float));
        db.copy_from_host(bias.data(), H * sizeof(float));
        dx_fp16.copy_from_host(
            x_fp16.data(), H * sizeof(__half));
        dg_fp16.copy_from_host(
            gamma_fp16.data(), H * sizeof(__half));
        db_fp16.copy_from_host(
            bias_fp16.data(), H * sizeof(__half));

        bool all_pass = true;

        {
            constexpr int TOKENS = 2;
            constexpr int Q_FEATURES = 3;
            constexpr int KV_FEATURES = 2;
            constexpr int QKV_FEATURES =
                Q_FEATURES + 2 * KV_FEATURES;
            std::vector<float> qkv(
                TOKENS * QKV_FEATURES);
            std::vector<float> expected_q(
                TOKENS * Q_FEATURES);
            std::vector<float> expected_k(
                TOKENS * KV_FEATURES);
            std::vector<float> expected_v(
                TOKENS * KV_FEATURES);
            for (int token = 0; token < TOKENS; ++token) {
                for (int feature = 0;
                     feature < QKV_FEATURES; ++feature) {
                    qkv[token * QKV_FEATURES + feature] =
                        0.1f * (token * QKV_FEATURES + feature);
                }
                for (int feature = 0; feature < Q_FEATURES; ++feature) {
                    expected_q[token * Q_FEATURES + feature] =
                        qkv[token * QKV_FEATURES + feature];
                }
                for (int feature = 0; feature < KV_FEATURES; ++feature) {
                    expected_k[token * KV_FEATURES + feature] =
                        qkv[token * QKV_FEATURES +
                            Q_FEATURES + feature];
                    expected_v[token * KV_FEATURES + feature] =
                        qkv[token * QKV_FEATURES +
                            Q_FEATURES + KV_FEATURES + feature];
                }
            }

            CudaBuffer qkv_device(qkv.size() * sizeof(float));
            CudaBuffer q_device(expected_q.size() * sizeof(float));
            CudaBuffer k_device(expected_k.size() * sizeof(float));
            CudaBuffer v_device(expected_v.size() * sizeof(float));
            qkv_device.copy_from_host(
                qkv.data(), qkv.size() * sizeof(float));
            edgeinfer::split_qkv_fp32(
                qkv_device.as<float>(),
                q_device.as<float>(),
                k_device.as<float>(),
                v_device.as<float>(),
                TOKENS, Q_FEATURES, KV_FEATURES);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> actual_q(expected_q.size());
            std::vector<float> actual_k(expected_k.size());
            std::vector<float> actual_v(expected_v.size());
            q_device.copy_to_host(
                actual_q.data(), actual_q.size() * sizeof(float));
            k_device.copy_to_host(
                actual_k.data(), actual_k.size() * sizeof(float));
            v_device.copy_to_host(
                actual_v.data(), actual_v.size() * sizeof(float));
            all_pass &= compare(
                expected_q, actual_q, "Fused QKV split Q");
            all_pass &= compare(
                expected_k, actual_k, "Fused QKV split K");
            all_pass &= compare(
                expected_v, actual_v, "Fused QKV split V");

            const auto qkv_fp16 = to_fp16(qkv);
            CudaBuffer qkv_fp16_device(
                qkv_fp16.size() * sizeof(__half));
            CudaBuffer q_fp16_device(
                expected_q.size() * sizeof(__half));
            CudaBuffer k_fp16_device(
                expected_k.size() * sizeof(__half));
            CudaBuffer v_fp16_device(
                expected_v.size() * sizeof(__half));
            qkv_fp16_device.copy_from_host(
                qkv_fp16.data(), qkv_fp16.size() * sizeof(__half));
            edgeinfer::split_qkv_fp16(
                qkv_fp16_device.as<__half>(),
                q_fp16_device.as<__half>(),
                k_fp16_device.as<__half>(),
                v_fp16_device.as<__half>(),
                TOKENS, Q_FEATURES, KV_FEATURES);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__half> actual_q_fp16(expected_q.size());
            std::vector<__half> actual_k_fp16(expected_k.size());
            std::vector<__half> actual_v_fp16(expected_v.size());
            q_fp16_device.copy_to_host(
                actual_q_fp16.data(),
                actual_q_fp16.size() * sizeof(__half));
            k_fp16_device.copy_to_host(
                actual_k_fp16.data(),
                actual_k_fp16.size() * sizeof(__half));
            v_fp16_device.copy_to_host(
                actual_v_fp16.data(),
                actual_v_fp16.size() * sizeof(__half));
            all_pass &= compare_fp16(
                expected_q, actual_q_fp16, "FP16 Fused QKV split Q");
            all_pass &= compare_fp16(
                expected_k, actual_k_fp16, "FP16 Fused QKV split K");
            all_pass &= compare_fp16(
                expected_v, actual_v_fp16, "FP16 Fused QKV split V");
        }

        {
            constexpr int TOKENS = 2;
            constexpr int FEATURES = 4;
            std::vector<float> gate_up(
                TOKENS * 2 * FEATURES);
            std::vector<float> expected(TOKENS * FEATURES);
            for (int token = 0; token < TOKENS; ++token) {
                for (int feature = 0; feature < FEATURES; ++feature) {
                    const float gate =
                        std::sin((token * FEATURES + feature) * 0.2f);
                    const float up =
                        std::cos((token * FEATURES + feature) * 0.13f);
                    gate_up[token * 2 * FEATURES + feature] = gate;
                    gate_up[token * 2 * FEATURES + FEATURES + feature] =
                        up;
                    expected[token * FEATURES + feature] =
                        gate / (1.0f + std::exp(-gate)) * up;
                }
            }

            CudaBuffer gate_up_device(
                gate_up.size() * sizeof(float));
            CudaBuffer output_device(
                expected.size() * sizeof(float));
            gate_up_device.copy_from_host(
                gate_up.data(), gate_up.size() * sizeof(float));
            edgeinfer::silu_mul_interleaved_fp32(
                gate_up_device.as<float>(),
                output_device.as<float>(),
                TOKENS, FEATURES);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> actual(expected.size());
            output_device.copy_to_host(
                actual.data(), actual.size() * sizeof(float));
            all_pass &= compare(
                expected, actual, "Fused Gate-Up SiLU Mul");

            const auto gate_up_fp16 = to_fp16(gate_up);
            CudaBuffer gate_up_fp16_device(
                gate_up_fp16.size() * sizeof(__half));
            CudaBuffer output_fp16_device(
                expected.size() * sizeof(__half));
            gate_up_fp16_device.copy_from_host(
                gate_up_fp16.data(),
                gate_up_fp16.size() * sizeof(__half));
            edgeinfer::silu_mul_interleaved_fp16(
                gate_up_fp16_device.as<__half>(),
                output_fp16_device.as<__half>(),
                TOKENS, FEATURES);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__half> actual_fp16(expected.size());
            output_fp16_device.copy_to_host(
                actual_fp16.data(),
                actual_fp16.size() * sizeof(__half));
            all_pass &= compare_fp16(
                expected, actual_fp16,
                "FP16 Fused Gate-Up SiLU Mul");
        }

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
            dout.as<float>(), 1, H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dout.copy_to_host(actual.data(), H * sizeof(float));
        all_pass &= compare(ref, actual, "RMSNorm");

        // Bias Add: modifies the GPU input in place
        edgeinfer::bias_add_fp32(
            dx.as<float>(), db.as<float>(), 1, H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dx.copy_to_host(actual.data(), H * sizeof(float));

        for (int i = 0; i < H; ++i)
            ref[i] = x[i] + bias[i];

        all_pass &= compare(ref, actual, "Bias Add");

        // Restore original x for the residual test
        dx.copy_from_host(x.data(), H * sizeof(float));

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
            dout_fp16.as<__half>(), 1, H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dout_fp16.copy_to_host(
            actual_fp16.data(), H * sizeof(__half));
        all_pass &= compare_fp16(
            ref, actual_fp16, "FP16 RMSNorm");

        edgeinfer::bias_add_fp16(
            dx_fp16.as<__half>(), db_fp16.as<__half>(), 1, H);

        CUDA_CHECK(cudaDeviceSynchronize());
        dx_fp16.copy_to_host(
            actual_fp16.data(), H * sizeof(__half));
        for (int i = 0; i < H; ++i) {
            ref[i] = x[i] + bias[i];
        }
        all_pass &= compare_fp16(
            ref, actual_fp16, "FP16 Bias Add");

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

        edgeinfer::rmsnorm_fp16(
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
        edgeinfer::bias_add_fp16(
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
