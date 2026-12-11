
#include "edgeinfer/model/decoder_layer.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using Vec = std::vector<float>;

std::vector<__half> to_fp16(const Vec& values) {
    std::vector<__half> result(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        result[i] = __float2half(values[i]);
    }
    return result;
}

constexpr int H = 896;
constexpr int M = 4864;
constexpr int QH = 14;
constexpr int KVH = 2;
constexpr int D = 64;
constexpr int K = KVH * D;
constexpr double BASE = 1000000.0;

Vec make_data(size_t n, double phase, double scale) {
    Vec v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = float(scale *
            (std::sin(i * 0.017 + phase) +
             0.3 * std::cos(i * 0.031 - phase)));
    return v;
}

Vec cpu_linear(const Vec& x, const Vec& w,
               int in, int out) {
    Vec y(out);
    for (int o = 0; o < out; ++o) {
        double sum = 0;
        for (int i = 0; i < in; ++i)
            sum += double(x[i]) * w[o * in + i];
        y[o] = float(sum);
    }
    return y;
}

Vec cpu_norm(const Vec& x, const Vec& gamma) {
    double sum = 0;
    for (float v : x)
        sum += double(v) * v;

    double scale = 1.0 /
        std::sqrt(sum / x.size() + 1e-6);

    Vec y(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        y[i] = float(double(x[i]) * scale * gamma[i]);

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

            x[a] = float(
                x0 * std::cos(angle) -
                x1 * std::sin(angle));

            x[b] = float(
                x1 * std::cos(angle) +
                x0 * std::sin(angle));
        }
    }
}

Vec cpu_gqa(const Vec& q, const Vec& ck,
            const Vec& cv, int length) {
    Vec out(H);
    for (int h = 0; h < QH; ++h) {
        int kh = h / (QH / KVH);
        std::vector<double> scores(length);
        double maximum = -INFINITY;

        for (int t = 0; t < length; ++t) {
            double dot = 0;
            int offset = (t * KVH + kh) * D;

            for (int d = 0; d < D; ++d)
                dot += double(q[h * D + d]) *
                       ck[offset + d];

            scores[t] = dot / std::sqrt(double(D));
            maximum = std::max(maximum, scores[t]);
        }

        double denom = 0;
        for (double& s : scores) {
            s = std::exp(s - maximum);
            denom += s;
        }

        for (int d = 0; d < D; ++d) {
            double sum = 0;
            for (int t = 0; t < length; ++t) {
                int offset = (t * KVH + kh) * D;
                sum += scores[t] / denom *
                       cv[offset + d];
            }
            out[h * D + d] = float(sum);
        }
    }
    return out;
}

void add_inplace(Vec& x, const Vec& y) {
    for (size_t i = 0; i < x.size(); ++i)
        x[i] += y[i];
}

struct CPUWeights {
    Vec n1, n2, wq, wk, wv, wo, bq, bk, bv;
    Vec gate, up, down;
};

struct CPUDecoder {
    const CPUWeights& w;
    Vec cache_k, cache_v;
    int position = 0;

    Vec forward(const Vec& x) {
        Vec norm = cpu_norm(x, w.n1);

        Vec q = cpu_linear(norm, w.wq, H, H);
        Vec k = cpu_linear(norm, w.wk, H, K);
        Vec v = cpu_linear(norm, w.wv, H, K);

        add_inplace(q, w.bq);
        add_inplace(k, w.bk);
        add_inplace(v, w.bv);

        cpu_rope(q, QH, position);
        cpu_rope(k, KVH, position);

        cache_k.insert(cache_k.end(),
                       k.begin(), k.end());
        cache_v.insert(cache_v.end(),
                       v.begin(), v.end());

        Vec context = cpu_gqa(
            q, cache_k, cache_v, position + 1);

        Vec attn_out = cpu_linear(
            context, w.wo, H, H);

        Vec hidden = x;
        add_inplace(hidden, attn_out);

        Vec mlp_input = cpu_norm(hidden, w.n2);
        Vec g = cpu_linear(mlp_input, w.gate, H, M);
        Vec u = cpu_linear(mlp_input, w.up, H, M);

        for (int i = 0; i < M; ++i) {
            double z = g[i];
            g[i] = float(
                (z / (1.0 + std::exp(-z))) * u[i]);
        }

        Vec mlp_out = cpu_linear(g, w.down, M, H);
        add_inplace(hidden, mlp_out);

        ++position;
        return hidden;
    }

    void reset() {
        cache_k.clear();
        cache_v.clear();
        position = 0;
    }
};

bool compare(const Vec& a, const Vec& b) {
    double max_error = 0.0;
    int failures = 0;

    if (a.size() != b.size()) return false;

    for (size_t i = 0; i < a.size(); ++i) {
        double error = std::abs(double(a[i]) - b[i]);
        max_error = std::max(max_error, error);

        double tolerance =
            1e-4 + 1e-4 * std::abs(double(a[i]));

        if (!std::isfinite(b[i]) || error > tolerance)
            ++failures;
    }

    std::cout << " max_error=" << max_error
              << " failures=" << failures;

    return failures == 0;
}

bool compare_fp16(const Vec& expected, const std::vector<__half>& actual) {
    if (expected.size() != actual.size()) return false;

    double max_error = 0.0;
    int failures = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float value = __half2float(actual[i]);
        const double error =
            std::abs(double(expected[i]) - value);
        const double tolerance =
            3e-3 + 2e-3 * std::abs(double(expected[i]));
        max_error = std::max(max_error, error);
        if (!std::isfinite(value) || error > tolerance) {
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

        CPUWeights w{
            make_data(H, 0.1, 0.1),
            make_data(H, 0.2, 0.1),
            make_data(H * H, 0.3, 0.01),
            make_data(K * H, 0.4, 0.01),
            make_data(K * H, 0.5, 0.01),
            make_data(H * H, 0.6, 0.01),
            make_data(H, 0.7, 0.01),
            make_data(K, 0.8, 0.01),
            make_data(K, 0.9, 0.01),
            make_data(M * H, 1.0, 0.005),
            make_data(M * H, 1.1, 0.005),
            make_data(H * M, 1.2, 0.005)
        };

        // Allocate and upload weights once.
        auto upload = [](const Vec& v) {
            CudaBuffer b(v.size() * sizeof(float));
            b.copy_from_host(v.data(), b.size_bytes());
            return b;
        };

        Vec qkv = w.wq;
        qkv.insert(qkv.end(), w.wk.begin(), w.wk.end());
        qkv.insert(qkv.end(), w.wv.begin(), w.wv.end());
        Vec qkv_bias = w.bq;
        qkv_bias.insert(qkv_bias.end(), w.bk.begin(), w.bk.end());
        qkv_bias.insert(qkv_bias.end(), w.bv.begin(), w.bv.end());
        Vec gate_up = w.gate;
        gate_up.insert(gate_up.end(), w.up.begin(), w.up.end());

        CudaBuffer dn1 = upload(w.n1);
        CudaBuffer dn2 = upload(w.n2);
        CudaBuffer dqkv = upload(qkv);
        CudaBuffer dbqkv = upload(qkv_bias);
        CudaBuffer dwo = upload(w.wo);
        CudaBuffer dgate_up = upload(gate_up);
        CudaBuffer dd  = upload(w.down);

        edgeinfer::DecoderWeights weights{
            dn1.as<float>(), dn2.as<float>(),
            dqkv.as<float>(), dbqkv.as<float>(),
            dwo.as<float>(), dgate_up.as<float>(),
            dd.as<float>()
        };

        auto upload_fp16 = [](const Vec& values) {
            const auto half_values = to_fp16(values);
            CudaBuffer buffer(
                half_values.size() * sizeof(__half));
            buffer.copy_from_host(
                half_values.data(), buffer.size_bytes());
            return buffer;
        };

        CudaBuffer dn1_fp16 = upload_fp16(w.n1);
        CudaBuffer dn2_fp16 = upload_fp16(w.n2);
        CudaBuffer dqkv_fp16 = upload_fp16(qkv);
        CudaBuffer dbqkv_fp16 = upload_fp16(qkv_bias);
        CudaBuffer dwo_fp16 = upload_fp16(w.wo);
        CudaBuffer dgate_up_fp16 = upload_fp16(gate_up);
        CudaBuffer dd_fp16 = upload_fp16(w.down);

        edgeinfer::DecoderWeightsFP16 weights_fp16{
            dn1_fp16.as<__half>(), dn2_fp16.as<__half>(),
            dqkv_fp16.as<__half>(), dbqkv_fp16.as<__half>(),
            dwo_fp16.as<__half>(), dgate_up_fp16.as<__half>(),
            dd_fp16.as<__half>()
        };

        edgeinfer::DecoderLayer gpu(
            handle.get(), weights, 16);
        edgeinfer::DecoderLayer gpu_fp16(
            handle.get(), weights_fp16, 16);

        CPUDecoder cpu{w};

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer dy(H * sizeof(float));
        CudaBuffer dx_fp16(H * sizeof(__half));
        CudaBuffer dy_fp16(H * sizeof(__half));

        bool all_pass = true;

        bool invalid_decode_rejected = false;
        try {
            gpu.forward(
                dx.as<float>(), dy.as<float>(), 2, true);
        } catch (const std::invalid_argument&) {
            invalid_decode_rejected = true;
        }
        all_pass &= invalid_decode_rejected &&
            gpu.cache_length() == 0;

        for (int pos = 0; pos < 5; ++pos) {
            Vec x = make_data(H, 1.5 + pos, 0.3);
            Vec expected = cpu.forward(x);

            dx.copy_from_host(x.data(), H * sizeof(float));
            gpu.forward(dx.as<float>(), dy.as<float>(), 1, true);

            Vec actual(H);
            dy.copy_to_host(actual.data(),
                            H * sizeof(float));

            bool ok = compare(expected, actual);
            ok = ok && gpu.cache_length() == pos + 1;
            all_pass &= ok;

            const auto x_fp16 = to_fp16(x);
            dx_fp16.copy_from_host(
                x_fp16.data(), x_fp16.size() * sizeof(__half));
            gpu_fp16.forward(
                dx_fp16.as<__half>(), dy_fp16.as<__half>(), 1, true);
            std::vector<__half> actual_fp16(H);
            dy_fp16.copy_to_host(
                actual_fp16.data(),
                actual_fp16.size() * sizeof(__half));
            const bool fp16_ok =
                compare_fp16(expected, actual_fp16) &&
                gpu_fp16.cache_length() == pos + 1;
            all_pass &= fp16_ok;

            std::cout << "Position " << pos
                      << (ok ? " PASS" : " FAIL") << "\n";
            std::cout << "FP16 position " << pos
                      << (fp16_ok ? " PASS" : " FAIL") << "\n";
        }

        // Reset and repeat the same first token.
        gpu.reset();
        gpu_fp16.reset();
        cpu.reset();

        Vec x = make_data(H, 1.5, 0.3);
        Vec expected = cpu.forward(x);

        dx.copy_from_host(x.data(), H * sizeof(float));
        gpu.forward(dx.as<float>(), dy.as<float>(), 1, true);

        Vec actual(H);
        dy.copy_to_host(actual.data(), H * sizeof(float));

        bool reset_ok = gpu.cache_length() == 1;
        reset_ok = compare(expected, actual) && reset_ok;
        all_pass &= reset_ok;

        const auto x_fp16 = to_fp16(x);
        dx_fp16.copy_from_host(
            x_fp16.data(), x_fp16.size() * sizeof(__half));
        gpu_fp16.forward(
            dx_fp16.as<__half>(), dy_fp16.as<__half>(), 1, true);
        std::vector<__half> actual_fp16(H);
        dy_fp16.copy_to_host(
            actual_fp16.data(),
            actual_fp16.size() * sizeof(__half));
        const bool fp16_reset_ok =
            compare_fp16(expected, actual_fp16) &&
            gpu_fp16.cache_length() == 1;
        all_pass &= fp16_reset_ok;

        std::cout << "Reset and reuse: "
                  << (reset_ok ? "PASS" : "FAIL") << "\n";
        std::cout << "FP16 reset and reuse: "
                  << (fp16_reset_ok ? "PASS" : "FAIL") << "\n";

        std::cout << "\nFinal result: "
                  << (all_pass ? "ALL PASS" : "FAIL")
                  << "\n";

        return all_pass ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
