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

std::vector<float> cpu_gqa_prefill(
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
        auto expected = cpu_gqa_prefill(q, k, v);

        CudaBuffer dq(q.size() * sizeof(float));
        CudaBuffer dk(k.size() * sizeof(float));
        CudaBuffer dv(v.size() * sizeof(float));
        CudaBuffer output(expected.size() * sizeof(float));
        dq.copy_from_host(q.data(), dq.size_bytes());
        dk.copy_from_host(k.data(), dk.size_bytes());
        dv.copy_from_host(v.data(), dv.size_bytes());

        edgeinfer::gqa_prefill(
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
        return passed ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
