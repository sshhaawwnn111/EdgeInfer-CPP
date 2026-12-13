#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/kernels/attention.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

constexpr int Q_HEADS = 4;
constexpr int KV_HEADS = 2;
constexpr int HEAD_DIM = 8;
constexpr int QUERY_START = 2;
constexpr int QUERY_TOKENS = 4;
constexpr int CACHE_LENGTH = QUERY_START + QUERY_TOKENS;

float value_at(int index, float phase) {
    return std::sin(index * 0.17f + phase) * 0.3f +
           std::cos(index * 0.11f - phase) * 0.2f;
}

std::vector<float> make_data(int size, float phase) {
    std::vector<float> values(size);
    for (int i = 0; i < size; ++i) {
        values[i] = value_at(i, phase);
    }
    return values;
}

std::vector<__half> to_fp16(const std::vector<float>& values) {
    std::vector<__half> result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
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

    double max_error = 0.0;
    int failures = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float value = __half2float(actual[i]);
        const double error =
            std::abs(double(value) - expected[i]);
        const double tolerance =
            2e-3 + 2e-3 * std::abs(expected[i]);
        max_error = std::max(max_error, error);
        if (!std::isfinite(value) || error > tolerance) {
            ++failures;
        }
    }

    const bool passed = failures == 0;
    std::cout << name << " max_error=" << max_error
              << " failures=" << failures << " "
              << (passed ? "PASS" : "FAIL") << "\n";
    return passed;
}

std::vector<float> cpu_gqa_causal(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v
) {
    std::vector<float> output(
        QUERY_TOKENS * Q_HEADS * HEAD_DIM);
    const int group_size = Q_HEADS / KV_HEADS;

    for (int query = 0; query < QUERY_TOKENS; ++query) {
        int length = QUERY_START + query + 1;
        for (int head = 0; head < Q_HEADS; ++head) {
            int kv_head = head / group_size;
            std::vector<double> scores(length);
            double maximum = -INFINITY;

            for (int token = 0; token < length; ++token) {
                double dot = 0.0;
                int q_offset =
                    (query * Q_HEADS + head) * HEAD_DIM;
                int kv_offset =
                    (token * KV_HEADS + kv_head) * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    dot += double(q[q_offset + d]) *
                           k[kv_offset + d];
                }
                scores[token] = dot / std::sqrt(double(HEAD_DIM));
                maximum = std::max(maximum, scores[token]);
            }

            double denominator = 0.0;
            for (double& score : scores) {
                score = std::exp(score - maximum);
                denominator += score;
            }

            int output_offset =
                (query * Q_HEADS + head) * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; ++d) {
                double sum = 0.0;
                for (int token = 0; token < length; ++token) {
                    int kv_offset =
                        (token * KV_HEADS + kv_head) * HEAD_DIM;
                    sum += scores[token] / denominator *
                           v[kv_offset + d];
                }
                output[output_offset + d] = float(sum);
            }
        }
    }

    return output;
}

} // namespace

int main() {
    try {
        auto q = make_data(
            QUERY_TOKENS * Q_HEADS * HEAD_DIM, 0.3f);
        auto k = make_data(
            CACHE_LENGTH * KV_HEADS * HEAD_DIM, 0.7f);
        auto v = make_data(
            CACHE_LENGTH * KV_HEADS * HEAD_DIM, 1.1f);
        auto expected = cpu_gqa_causal(q, k, v);

        CudaBuffer dq(q.size() * sizeof(float));
        CudaBuffer dk(k.size() * sizeof(float));
        CudaBuffer dv(v.size() * sizeof(float));
        CudaBuffer output(expected.size() * sizeof(float));
        dq.copy_from_host(q.data(), dq.size_bytes());
        dk.copy_from_host(k.data(), dk.size_bytes());
        dv.copy_from_host(v.data(), dv.size_bytes());

        edgeinfer::gqa_causal(
            dq.as<float>(),
            dk.as<float>(),
            dv.as<float>(),
            output.as<float>(),
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
            QUERY_START,
            QUERY_TOKENS,
            CACHE_LENGTH);

        std::vector<float> actual(expected.size());
        output.copy_to_host(actual.data(), output.size_bytes());

        double max_error = 0.0;
        bool passed = true;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            double error =
                std::abs(double(actual[i]) - expected[i]);
            max_error = std::max(max_error, error);
            passed = passed &&
                std::isfinite(actual[i]) &&
                error <= 1e-5 + 1e-5 * std::abs(expected[i]);
        }

        std::cout << "Batched causal GQA max_error="
                  << max_error << " "
                  << (passed ? "PASS" : "FAIL") << "\n";

        auto q_fp16 = to_fp16(q);
        auto k_fp16 = to_fp16(k);
        auto v_fp16 = to_fp16(v);
        CudaBuffer dq_fp16(q_fp16.size() * sizeof(__half));
        CudaBuffer dk_fp16(k_fp16.size() * sizeof(__half));
        CudaBuffer dv_fp16(v_fp16.size() * sizeof(__half));
        CudaBuffer output_fp16(expected.size() * sizeof(__half));
        dq_fp16.copy_from_host(
            q_fp16.data(), q_fp16.size() * sizeof(__half));
        dk_fp16.copy_from_host(
            k_fp16.data(), k_fp16.size() * sizeof(__half));
        dv_fp16.copy_from_host(
            v_fp16.data(), v_fp16.size() * sizeof(__half));

        edgeinfer::gqa_causal_fp16(
            dq_fp16.as<__half>(),
            dk_fp16.as<__half>(),
            dv_fp16.as<__half>(),
            output_fp16.as<__half>(),
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
            QUERY_START,
            QUERY_TOKENS,
            CACHE_LENGTH);

        std::vector<__half> actual_fp16(expected.size());
        output_fp16.copy_to_host(
            actual_fp16.data(),
            actual_fp16.size() * sizeof(__half));
        passed &= compare_fp16(
            expected, actual_fp16, "FP16 Batched causal GQA");

        const std::size_t last_query_offset =
            static_cast<std::size_t>(QUERY_TOKENS - 1) *
            Q_HEADS * HEAD_DIM;
        std::vector<__half> last_query_fp16(
            q_fp16.begin() + last_query_offset,
            q_fp16.end());
        CudaBuffer dlast_query(
            last_query_fp16.size() * sizeof(__half));
        CudaBuffer decode_output(
            Q_HEADS * HEAD_DIM * sizeof(__half));
        dlast_query.copy_from_host(
            last_query_fp16.data(),
            last_query_fp16.size() * sizeof(__half));

        edgeinfer::gqa_causal_fp16(
            dlast_query.as<__half>(),
            dk_fp16.as<__half>(),
            dv_fp16.as<__half>(),
            decode_output.as<__half>(),
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
            CACHE_LENGTH - 1,
            1,
            CACHE_LENGTH);

        std::vector<float> decode_expected(
            expected.end() - Q_HEADS * HEAD_DIM,
            expected.end());
        std::vector<__half> decode_actual(
            Q_HEADS * HEAD_DIM);
        decode_output.copy_to_host(
            decode_actual.data(),
            decode_actual.size() * sizeof(__half));
        passed &= compare_fp16(
            decode_expected, decode_actual, "FP16 GQA decode");

        return passed ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
