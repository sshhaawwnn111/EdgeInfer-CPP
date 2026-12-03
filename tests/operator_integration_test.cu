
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
                QH, D, pos);

            edgeinfer::apply_rope(
                dk.as<float>(), rk.as<float>(),
                KVH, D, pos);

            cache.append(
                rk.as<float>(),
                dv.as<float>(),
                1);

            edgeinfer::gqa_decode(
                rq.as<float>(),
                cache.keys(),
                cache.values(),
                dout.as<float>(),
                QH, KVH, D,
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

        std::cout << "\nFinal result: "
                  << (all_pass ? "ALL PASS" : "FAIL")
                  << "\n";

        return all_pass ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
