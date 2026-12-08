
#include "edgeinfer/model/attention_layer.h"
#include "edgeinfer/kernels/linear.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int H = 896;
constexpr int KH = 2;
constexpr int QH = 14;
constexpr int D = 64;
constexpr int K = KH * D;
constexpr double BASE = 1000000.0;

using Vec = std::vector<float>;

Vec make_data(size_t n, double phase, double scale) {
    Vec result(n);
    for (size_t i = 0; i < n; ++i) {
        result[i] = float(scale *
            (std::sin(i * 0.017 + phase) +
             0.3 * std::cos(i * 0.031 - phase)));
    }
    return result;
}

// CPU Linear: X [in], W [out, in]
Vec cpu_linear(
    const Vec& x,
    const Vec& w,
    int in,
    int out
) {
    Vec y(out, 0.0f);

    for (int o = 0; o < out; ++o) {
        double sum = 0.0;
        for (int i = 0; i < in; ++i) {
            sum += double(x[i]) * w[o * in + i];
        }
        y[o] = float(sum);
    }
    return y;
}

void cpu_rope(Vec& x, int heads, int position) {
    for (int h = 0; h < heads; ++h) {
        for (int j = 0; j < D / 2; ++j) {
            double angle = position *
                std::pow(BASE, -2.0 * j / D);

            int a = h * D + j;
            int b = a + D / 2;

            double x0 = x[a];
            double x1 = x[b];
            double c = std::cos(angle);
            double s = std::sin(angle);

            x[a] = float(x0 * c - x1 * s);
            x[b] = float(x1 * c + x0 * s);
        }
    }
}

Vec cpu_gqa(
    const Vec& q,
    const Vec& cache_k,
    const Vec& cache_v,
    int length
) {
    Vec result(H, 0.0f);

    for (int h = 0; h < QH; ++h) {
        int kvh = h / (QH / KH);
        Vec scores(length);
        double maximum = -INFINITY;

        for (int t = 0; t < length; ++t) {
            double dot = 0.0;
            int offset = (t * KH + kvh) * D;

            for (int d = 0; d < D; ++d) {
                dot += double(q[h * D + d]) *
                       cache_k[offset + d];
            }

            scores[t] = float(dot / std::sqrt(double(D)));
            maximum = std::max(maximum,
                               double(scores[t]));
        }

        double denominator = 0.0;
        for (auto& s : scores) {
            s = float(std::exp(double(s) - maximum));
            denominator += s;
        }

        for (int d = 0; d < D; ++d) {
            double value = 0.0;

            for (int t = 0; t < length; ++t) {
                int offset = (t * KH + kvh) * D;
                value += (scores[t] / denominator) *
                         cache_v[offset + d];
            }

            result[h * D + d] = float(value);
        }
    }

    return result;
}

bool compare(const Vec& expected, const Vec& actual) {
    if (expected.size() != actual.size()) return false;

    double max_error = 0.0;
    int failures = 0;

    for (size_t i = 0; i < expected.size(); ++i) {
        double error = std::abs(
            double(expected[i]) - actual[i]);

        max_error = std::max(max_error, error);

        double tolerance =
            1e-4 + 1e-4 * std::abs(double(expected[i]));

        if (!std::isfinite(actual[i]) ||
            error > tolerance) {
            ++failures;
        }
    }

    std::cout << " max_error=" << max_error
              << " failures=" << failures;

    return failures == 0;
}

int main() {
    try {
        edgeinfer::CublasHandle handle;

        // Test weights. Not real Qwen weights.
        Vec wq = make_data(H * H, 0.1, 0.02);
        Vec wk = make_data(K * H, 0.2, 0.02);
        Vec wv = make_data(K * H, 0.3, 0.02);
        Vec wo = make_data(H * H, 0.4, 0.02);
        Vec bq = make_data(H, 0.7, 0.01);
        Vec bk = make_data(K, 0.8, 0.01);
        Vec bv = make_data(K, 0.9, 0.01);

        CudaBuffer dwq(wq.size() * sizeof(float));
        CudaBuffer dwk(wk.size() * sizeof(float));
        CudaBuffer dwv(wv.size() * sizeof(float));
        CudaBuffer dwo(wo.size() * sizeof(float));
        CudaBuffer dbq(bq.size() * sizeof(float));
        CudaBuffer dbk(bk.size() * sizeof(float));
        CudaBuffer dbv(bv.size() * sizeof(float));

        dwq.copy_from_host(wq.data(), dwq.size_bytes());
        dwk.copy_from_host(wk.data(), dwk.size_bytes());
        dwv.copy_from_host(wv.data(), dwv.size_bytes());
        dwo.copy_from_host(wo.data(), dwo.size_bytes());
        dbq.copy_from_host(bq.data(), dbq.size_bytes());
        dbk.copy_from_host(bk.data(), dbk.size_bytes());
        dbv.copy_from_host(bv.data(), dbv.size_bytes());

        edgeinfer::AttentionLayer layer(
            handle.get(),
            dwq.as<float>(), dwk.as<float>(),
            dwv.as<float>(), dwo.as<float>(),
            dbq.as<float>(), dbk.as<float>(),
            dbv.as<float>(), 16);

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer dy(H * sizeof(float));

        Vec cpu_cache_k, cpu_cache_v;
        bool all_pass = true;

        for (int pos = 0; pos < 5; ++pos) {
            Vec x = make_data(H, 0.5 + pos, 0.3);

            // Independent CPU reference
            Vec q = cpu_linear(x, wq, H, H);
            Vec k = cpu_linear(x, wk, H, K);
            Vec v = cpu_linear(x, wv, H, K);

            for (int i = 0; i < H; ++i) {
                q[i] += bq[i];
            }

            for (int i = 0; i < K; ++i) {
                k[i] += bk[i];
                v[i] += bv[i];
            }

            cpu_rope(q, QH, pos);
            cpu_rope(k, KH, pos);

            cpu_cache_k.insert(
                cpu_cache_k.end(), k.begin(), k.end());
            cpu_cache_v.insert(
                cpu_cache_v.end(), v.begin(), v.end());

            Vec context = cpu_gqa(
                q, cpu_cache_k, cpu_cache_v, pos + 1);

            Vec expected = cpu_linear(
                context, wo, H, H);

            // GPU full attention layer
            dx.copy_from_host(x.data(), H * sizeof(float));
            layer.forward(dx.as<float>(), dy.as<float>());

            Vec actual(H);
            dy.copy_to_host(
                actual.data(), H * sizeof(float));

            bool passed = compare(expected, actual);
            passed = passed &&
                layer.cache_length() == pos + 1;

            all_pass = all_pass && passed;

            std::cout << "Position " << pos
                      << (passed ? " PASS" : " FAIL")
                      << "\n";
        }

        // Verify cache reset
        layer.reset();

        bool reset_ok = (layer.cache_length() == 0);
        all_pass = all_pass && reset_ok;

        std::cout << "Cache reset: "
                  << (reset_ok ? "PASS" : "FAIL")
                  << "\n";

        constexpr int batch_tokens = 3;
        edgeinfer::AttentionLayer batch_gpu(
            handle.get(),
            dwq.as<float>(), dwk.as<float>(),
            dwv.as<float>(), dwo.as<float>(),
            dbq.as<float>(), dbk.as<float>(),
            dbv.as<float>(), 16, 2);
        edgeinfer::AttentionLayer serial_gpu(
            handle.get(),
            dwq.as<float>(), dwk.as<float>(),
            dwv.as<float>(), dwo.as<float>(),
            dbq.as<float>(), dbk.as<float>(),
            dbv.as<float>(), 16);

        Vec prefix = make_data(H, 2.1, 0.3);
        dx.copy_from_host(prefix.data(), H * sizeof(float));
        batch_gpu.forward(dx.as<float>(), dy.as<float>());
        serial_gpu.forward(dx.as<float>(), dy.as<float>());

        Vec batch_input(batch_tokens * H);
        for (int token = 0; token < batch_tokens; ++token) {
            Vec values = make_data(H, 2.2 + token, 0.3);
            std::copy(
                values.begin(),
                values.end(),
                batch_input.begin() + token * H);
        }

        CudaBuffer dbatch_input(
            batch_input.size() * sizeof(float));
        CudaBuffer dbatch_output(
            batch_input.size() * sizeof(float));
        dbatch_input.copy_from_host(
            batch_input.data(), dbatch_input.size_bytes());

        batch_gpu.prefill(
            dbatch_input.as<float>(),
            dbatch_output.as<float>(),
            2);
        batch_gpu.prefill(
            dbatch_input.as<float>() + 2 * H,
            dbatch_output.as<float>() + 2 * H,
            batch_tokens - 2);

        Vec batched_output(batch_input.size());
        dbatch_output.copy_to_host(
            batched_output.data(), dbatch_output.size_bytes());

        bool batch_ok = true;
        for (int token = 0; token < batch_tokens; ++token) {
            const float* token_input =
                batch_input.data() + token * H;
            dx.copy_from_host(
                token_input, H * sizeof(float));
            serial_gpu.forward(dx.as<float>(), dy.as<float>());

            Vec serial_output(H);
            Vec token_batch_output(H);
            dy.copy_to_host(
                serial_output.data(), H * sizeof(float));
            std::copy_n(
                batched_output.begin() + token * H,
                H,
                token_batch_output.begin());

            batch_ok = compare(
                serial_output, token_batch_output) && batch_ok;
        }

        batch_ok = batch_ok &&
            batch_gpu.cache_length() == batch_tokens + 1 &&
            serial_gpu.cache_length() == batch_tokens + 1;
        all_pass &= batch_ok;

        std::cout << "Batched attention prefill: "
                  << (batch_ok ? "PASS" : "FAIL") << "\n";

        std::cout << "\nFinal result: "
                  << (all_pass ? "ALL PASS" : "FAIL")
                  << "\n";

        return all_pass ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
