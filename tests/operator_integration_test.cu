
#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/runtime/kv_cache.h"
#include "edgeinfer/kernels/rope.h"
#include "edgeinfer/kernels/attention.h"
#include "edgeinfer/core/cuda_check.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

constexpr int QH = 14;
constexpr int KVH = 2;
constexpr int D = 64;
constexpr int CAP = 16;
constexpr float BASE = 1000000.0f;

std::vector<float> make_data(int n, float phase) {
    std::vector<float> result(n);
    for (int i = 0; i < n; ++i) {
        result[i] = std::sin(i * 0.017f + phase);
    }
    return result;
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
    float max_error = 0.0f;
    int failures = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float value = __half2float(actual[i]);
        const float error = std::abs(expected[i] - value);
        const float tolerance =
            1e-3f + 2e-3f * std::abs(expected[i]);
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

void cpu_rope(std::vector<float>& x,
              int heads, int position) {
    for (int h = 0; h < heads; ++h) {
        for (int j = 0; j < D / 2; ++j) {
            double angle = position *
                std::pow(double(BASE), -2.0 * j / D);
            double c = std::cos(angle);
            double s = std::sin(angle);

            int a = h * D + j;
            int b = a + D / 2;
            double x0 = x[a];
            double x1 = x[b];

            x[a] = float(x0 * c - x1 * s);
            x[b] = float(x1 * c + x0 * s);
        }
    }
}

std::vector<float> cpu_attention(
    const std::vector<float>& q,
    const std::vector<float>& keys,
    const std::vector<float>& values,
    int length
) {
    std::vector<float> output(QH * D);

    for (int h = 0; h < QH; ++h) {
        int kvh = h / (QH / KVH);
        std::vector<double> scores(length);
        double maximum = -INFINITY;

        for (int t = 0; t < length; ++t) {
            double dot = 0.0;
            int k_offset = (t * KVH + kvh) * D;

            for (int d = 0; d < D; ++d) {
                dot += double(q[h * D + d]) *
                       keys[k_offset + d];
            }

            scores[t] = dot / std::sqrt(double(D));
            maximum = std::max(maximum, scores[t]);
        }

        double sum = 0.0;
        for (auto& score : scores) {
            score = std::exp(score - maximum);
            sum += score;
        }

        for (int d = 0; d < D; ++d) {
            double result = 0.0;
            for (int t = 0; t < length; ++t) {
                int offset = (t * KVH + kvh) * D;
                result += scores[t] / sum *
                          values[offset + d];
            }
            output[h * D + d] = float(result);
        }
    }

    return output;
}

int main() {
    try {
        KVCache cache(CAP, KVH, D);

        CudaBuffer dq(QH * D * sizeof(float));
        CudaBuffer dk(KVH * D * sizeof(float));
        CudaBuffer dv(KVH * D * sizeof(float));
        CudaBuffer rq(QH * D * sizeof(float));
        CudaBuffer rk(KVH * D * sizeof(float));
        CudaBuffer dout(QH * D * sizeof(float));

        std::vector<float> cpu_k;
        std::vector<float> cpu_v;
        bool all_pass = true;

        for (int pos = 0; pos < 5; ++pos) {
            auto q = make_data(QH * D, 0.1f + pos);
            auto k = make_data(KVH * D, 0.2f + pos);
            auto v = make_data(KVH * D, 0.3f + pos);

            auto q_ref = q;
            auto k_ref = k;

            cpu_rope(q_ref, QH, pos);
            cpu_rope(k_ref, KVH, pos);

            cpu_k.insert(cpu_k.end(),
                         k_ref.begin(), k_ref.end());
            cpu_v.insert(cpu_v.end(),
                         v.begin(), v.end());

            auto expected =
                cpu_attention(q_ref, cpu_k, cpu_v, pos + 1);

            dq.copy_from_host(q.data(),
                              QH * D * sizeof(float));
            dk.copy_from_host(k.data(),
                              KVH * D * sizeof(float));
            dv.copy_from_host(v.data(),
                              KVH * D * sizeof(float));

            edgeinfer::apply_rope(
                dq.as<float>(), rq.as<float>(),
                1, QH, D, pos);

            edgeinfer::apply_rope(
                dk.as<float>(), rk.as<float>(),
                1, KVH, D, pos);

            cache.append(
                rk.as<float>(),
                dv.as<float>(),
                1);

            edgeinfer::gqa_causal(
                rq.as<float>(),
                cache.keys(),
                cache.values(),
                dout.as<float>(),
                QH, KVH, D,
                pos, 1,
                cache.length());

            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> actual(QH * D);
            dout.copy_to_host(
                actual.data(), QH * D * sizeof(float));

            float max_error = 0.0f;
            int failures = 0;

            for (size_t i = 0; i < actual.size(); ++i) {
                float error = std::abs(
                    actual[i] - expected[i]);

                max_error = std::max(max_error, error);

                float tolerance =
                    1e-4f + 1e-4f * std::abs(expected[i]);

                if (!std::isfinite(actual[i]) ||
                    error > tolerance) {
                    ++failures;
                }
            }

            bool passed =
                failures == 0 &&
                cache.length() == pos + 1;

            all_pass &= passed;

            std::cout
                << "Position " << pos
                << " max_error=" << max_error
                << " failures=" << failures
                << " " << (passed ? "PASS" : "FAIL")
                << "\n";
        }

        auto rope_input = make_data(QH * D, 1.7f);
        auto rope_input_fp16 = to_fp16(rope_input);
        std::vector<float> rope_input_quantized(QH * D);
        for (size_t i = 0; i < rope_input.size(); ++i) {
            rope_input_quantized[i] =
                __half2float(rope_input_fp16[i]);
        }

        auto rope_expected = rope_input_quantized;
        cpu_rope(rope_expected, QH, 4);

        CudaBuffer rope_input_device(
            rope_input_fp16.size() * sizeof(__half));
        CudaBuffer rope_output_device(
            rope_input_fp16.size() * sizeof(__half));
        rope_input_device.copy_from_host(
            rope_input_fp16.data(),
            rope_input_fp16.size() * sizeof(__half));

        edgeinfer::apply_rope_fp16(
            rope_input_device.as<__half>(),
            rope_output_device.as<__half>(),
            1, QH, D, 4);

        std::vector<__half> rope_actual_fp16(QH * D);
        rope_output_device.copy_to_host(
            rope_actual_fp16.data(),
            rope_actual_fp16.size() * sizeof(__half));
        const bool rope_fp16_ok = compare_fp16(
            rope_expected, rope_actual_fp16, "FP16 RoPE");
        all_pass &= rope_fp16_ok;

        constexpr int ROPE_TOKENS = 3;
        constexpr int ROPE_POSITION_START = 2;
        auto rope_batch_input =
            make_data(ROPE_TOKENS * QH * D, 2.4f);
        auto rope_batch_input_fp16 = to_fp16(rope_batch_input);
        std::vector<float> rope_batch_quantized(
            rope_batch_input.size());
        for (size_t i = 0; i < rope_batch_input.size(); ++i) {
            rope_batch_quantized[i] =
                __half2float(rope_batch_input_fp16[i]);
        }

        auto rope_batch_expected = rope_batch_quantized;
        for (int token = 0; token < ROPE_TOKENS; ++token) {
            std::vector<float> row(
                rope_batch_quantized.begin() + token * QH * D,
                rope_batch_quantized.begin() +
                    (token + 1) * QH * D);
            cpu_rope(
                row, QH, ROPE_POSITION_START + token);
            std::copy(
                row.begin(), row.end(),
                rope_batch_expected.begin() + token * QH * D);
        }

        CudaBuffer rope_batch_input_device(
            rope_batch_input_fp16.size() * sizeof(__half));
        CudaBuffer rope_batch_output_device(
            rope_batch_input_fp16.size() * sizeof(__half));
        rope_batch_input_device.copy_from_host(
            rope_batch_input_fp16.data(),
            rope_batch_input_fp16.size() * sizeof(__half));

        edgeinfer::apply_rope_fp16(
            rope_batch_input_device.as<__half>(),
            rope_batch_output_device.as<__half>(),
            ROPE_TOKENS, QH, D,
            ROPE_POSITION_START);

        std::vector<__half> rope_batch_actual_fp16(
            rope_batch_input_fp16.size());
        rope_batch_output_device.copy_to_host(
            rope_batch_actual_fp16.data(),
            rope_batch_actual_fp16.size() * sizeof(__half));
        const bool rope_batch_fp16_ok = compare_fp16(
            rope_batch_expected,
            rope_batch_actual_fp16,
            "FP16 Batched RoPE");
        all_pass &= rope_batch_fp16_ok;

        std::cout << "\nFinal result: "
                  << (all_pass ? "ALL PASS" : "FAIL")
                  << "\n";

        return all_pass ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
